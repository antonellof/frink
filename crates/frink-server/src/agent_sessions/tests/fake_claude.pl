#!/usr/bin/perl
# Speaks Claude Code's print mode as the tests need it, and asks as it does,
# over HTTP. What a message says decides what it does. It leaves its
# arguments, environment and folder beside itself.
use strict;
use warnings;
use Cwd qw(getcwd);
use HTTP::Tiny;
use JSON::PP;
use POSIX qw(setsid);
use Socket;

$| = 1;
my $json = JSON::PP->new->canonical;
(my $here = $0) =~ s{/[^/]*$}{/..};
sub leave { open my $f, '>>', "$here/$_[0]" or die; print $f $_[1]; close $f }
unlink "$here/args", "$here/env";
leave('args', join('', map { "$_\n" } @ARGV));
leave('env', join('', map { "$_=$ENV{$_}\n" } sort keys %ENV));
my %given;
for (my $i = 0; $i < @ARGV; $i++) { $given{$1} = $ARGV[$i + 1] if $ARGV[$i] =~ /^--(.*)/ }
my $id = $given{'session-id'} // $given{'resume'};
open my $config, '<', $given{'mcp-config'} or die;
my $frink = $json->decode(join '', <$config>)->{mcpServers}{frink};
my $http = HTTP::Tiny->new(timeout => 600, keep_alive => 0);
my $mode = -e "$here/mode" ? do { open my $f, '<', "$here/mode"; <$f> } : '';
my ($rpc, $tools) = (0, 0);

sub post {
    my ($method, $params, $quiet) = @_;
    my $message = { jsonrpc => '2.0', method => $method, params => $params };
    $message->{id} = ++$rpc unless $quiet;
    my $headers = { 'content-type' => 'application/json', accept => 'application/json, text/event-stream', %{ $frink->{headers} } };
    my $answer = $http->post($frink->{url}, { headers => $headers, content => $json->encode($message) });
    leave('http', "$method $answer->{status}\n");
    return $quiet || $answer->{status} != 200 ? undef : $json->decode($answer->{content} =~ /^data: ?(.*)/m ? $1 : $answer->{content});
}
sub say_ { print $json->encode($_[0]), "\n" }
sub result {
    my $why = shift;
    say_({ type => 'result', subtype => 'success', is_error => $json->false, terminal_reason => $why, result => '' });
}
sub delta { say_({ type => 'stream_event', event => { type => 'content_block_delta', delta => { type => 'text_delta', text => $_[0] } } }) }

# Asks for a tool, and runs a command that was allowed as Claude Code does:
# in a session of its own, through the program it was given for that, with a
# copy of the user's shell set-up read first and a socket for its stdin.
sub tool {
    my ($name, $input) = @_;
    my $call = 'tu_' . ++$tools;
    say_({ type => 'assistant', message => { content => [{ type => 'tool_use', id => $call, name => $name, input => $input }] } });
    my $answer = post('tools/call', { name => 'approve', arguments => { tool_name => $name, input => $input, tool_use_id => $call } });
    my $text = $answer->{result}{content}[0]{text} // '{"behavior":"deny","message":"no answer"}';
    leave('answers', "$text\n");
    my $verdict = $json->decode($text);
    my ($yes, $out) = ($verdict->{behavior} eq 'allow', $verdict->{message});
    if ($yes && $name eq 'Bash') {
        # Its other end stays open here: bash asks who is there.
        socketpair(my $in, my $end, AF_UNIX, SOCK_STREAM, PF_UNSPEC) or die;
        my $pid = fork // die;
        if (!$pid) {
            setsid;
            open STDOUT, '>', "$here/out";
            open STDIN, '<&', $in or die;
            (my $command = $input->{command}) =~ s/'/'"'"'/g;
            my $copy = "$ENV{CLAUDE_CONFIG_DIR}/shell-snapshots/s.sh";
            exec $ENV{CLAUDE_CODE_SHELL_PREFIX}, "source $copy 2>/dev/null || true && eval '$command'";
        }
        waitpid $pid, 0;
        $out = do { open my $f, '<', "$here/out"; local $/; <$f> } // '';
    }
    $out //= 'done';
    say_({ type => 'user', message => { content => [{ type => 'tool_result', tool_use_id => $call, content => $out, is_error => $yes ? $json->false : $json->true }] },
        tool_result_meta => [{ id => $call, permission_decision => { decision => $yes ? 'accept' : 'reject' } }] });
}

$SIG{INT} = sub { leave('signals', "INT\n"); result('aborted_tools'); exit 0 };
post('initialize', { protocolVersion => '2025-11-25', clientInfo => { name => 'claude-code', version => $mode eq 'other' ? '9.9.9' : '2.1.358' } });
post('notifications/initialized', {}, 1);
post('tools/list', {});
while (my $line = <STDIN>) {
    leave('said', $line);
    my $text = $json->decode($line)->{message}{content}[0]{text};
    mkdir $_ for "$ENV{CLAUDE_CONFIG_DIR}", "$ENV{CLAUDE_CONFIG_DIR}/projects", "$ENV{CLAUDE_CONFIG_DIR}/projects/app";
    open my $kept, '>>', "$ENV{CLAUDE_CONFIG_DIR}/projects/app/$id.jsonl" or die; close $kept;
    say_({ type => 'system', subtype => 'init', cwd => getcwd(), session_id => $id, tools => [qw(Bash Edit Read)],
        mcp_servers => [{ name => 'frink', status => 'connected' }], permissionMode => $mode eq 'loose' ? 'acceptEdits' : 'default',
        slash_commands => [], skills => [], plugins => [{ source => 'cc-plugin-agents-md@builtin' }],
        apiKeySource => 'ANTHROPIC_API_KEY', claude_code_version => '2.1.358' });
    my $app = getcwd();
    if    ($text =~ /RUN (.*)/)  { tool('Bash', { command => $1 }) }
    elsif ($text =~ /READ (.*)/) { tool('Read', { file_path => $1 }) }
    elsif ($text =~ /EDIT/)      { tool('Edit', { file_path => "$app/a", old_string => 'x', new_string => 'y', replace_all => $json->false }) }
    elsif ($text =~ /GIVE UP/) {
        # Its request goes, or it says that it does not wait any more.
        my $pid = fork // die;
        if (!$pid) { $SIG{INT} = 'DEFAULT'; tool('Bash', { command => 'touch ran' }); POSIX::_exit(0) }
        sleep 2;
        if ($text =~ /POLITELY/) { post('notifications/cancelled', { requestId => $rpc + 1 }, 1) }
        else { kill 'KILL', $pid; waitpid $pid, 0 }
        sleep 60;
    }
    else { delta('Hel'); delta('lo'); say_({ type => 'assistant', message => { content => [{ type => 'text', text => 'Hello' }] } }) }
    result('completed');
}
