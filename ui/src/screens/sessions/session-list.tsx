import { useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router";
import { SquareTerminal, Trash2 } from "lucide-react";
import { Page, PageHeader, SectionTitle } from "@/components/page";
import { Confirm } from "@/components/ui/confirm";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { EmptyState, Notice } from "@/components/ui/feedback";
import { Field } from "@/components/ui/field";
import { Select } from "@/components/ui/select";
import {
  agentsOffer,
  deleteSession,
  sayWhy,
  startSession,
  type AgentSession,
  type AgentsOffer,
} from "@/lib/agent-sessions";
import type { HealthState } from "@/lib/use-health";
import { cn } from "@/lib/utils";
import { MessageBox } from "@/screens/sessions/message-box";
import { StateBadge } from "@/screens/sessions/state-badge";

export type Offered = Extract<AgentsOffer, { state: "on" }>;

export function SessionList({ offer: { view, trouble } }: { offer: Offered }) {
  const [error, setError] = useState<string | null>(null);
  const remove = (id: string) =>
    deleteSession(id).then(
      () => {
        setError(null);
        void agentsOffer.look();
      },
      (cause: unknown) => setError(sayWhy(cause)),
    );
  const names = new Map(view.agents.map((agent) => [agent.id, agent.name]));
  return (
    <Page className="max-w-4xl">
      <PageHeader
        title="Coding agents"
        description="An agent works in a project's folder on this computer, with the model loaded here. It asks you before each command, each change to a file, and each read outside the folder."
      />
      {trouble ? <Notice tone="warn">{trouble}</Notice> : null}
      <StartForm view={view} />
      <SectionTitle>Sessions</SectionTitle>
      {error ? <Notice tone="err">{error}</Notice> : null}
      <Card>
        {view.sessions.length ? (
          <ul className="divide-y divide-line">
            {view.sessions.map((session) => (
              <SessionRow
                key={session.id}
                session={session}
                agent={names.get(session.agent) ?? session.agent}
                onDelete={() => remove(session.id)}
              />
            ))}
          </ul>
        ) : (
          <EmptyState icon={SquareTerminal} title="No sessions yet">
            One that you start stays here, also after the server is restarted, until you delete it.
          </EmptyState>
        )}
      </Card>
    </Page>
  );
}

function SessionRow({
  session,
  agent,
  onDelete,
}: {
  session: AgentSession;
  agent: string;
  onDelete: () => void;
}) {
  const [deleting, setDeleting] = useState(false);
  return (
    <li className="flex items-center gap-2 pr-3 hover:bg-inset/50">
      <Link to={`/ui/sessions/${session.id}`} className="min-w-0 flex-1 space-y-1 px-4 py-3">
        <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <bdi className="min-w-0 truncate text-sm font-medium">{session.title}</bdi>
          <StateBadge state={session.state} />
        </span>
        <span className="flex flex-wrap gap-x-3 text-xs text-muted">
          <span>{agent}</span>
          <span className="exact min-w-0">{session.folder}</span>
          <time dateTime={new Date(session.created).toISOString()}>
            {new Date(session.created).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}
          </time>
        </span>
      </Link>
      {session.state === "ended" ? (
        <Button
          variant="ghost"
          size="iconSm"
          aria-label={`Delete the session: ${session.title}`}
          title="Delete the session"
          onClick={() => setDeleting(true)}
        >
          <Trash2 />
        </Button>
      ) : null}
      <Confirm
        open={deleting}
        title="Delete this session?"
        onConfirm={onDelete}
        onClose={() => setDeleting(false)}
      >
        <strong className="font-medium text-fg">{session.title}</strong> leaves the list, with what was said in it. This
        cannot be undone. The files in its folder stay as they are.
      </Confirm>
    </li>
  );
}

function StartForm({ view }: { view: Offered["view"] }) {
  const navigate = useNavigate();
  const model = useOutletContext<HealthState>()?.health?.model?.id;
  const [chosen, setAgent] = useState<string | null>(null);
  const [folder, setFolder] = useState(view.folders[0] ?? "");
  const agent = view.agents.find((a) => a.id === chosen) ?? view.agents.find((a) => a.installed) ?? view.agents[0];
  if (!agent) return <Notice tone="warn">This server knows no agent it could run.</Notice>;
  const start = async (text: string) => {
    const { id } = await startSession(agent.id, folder, text);
    void agentsOffer.look();
    navigate(`/ui/sessions/${id}`);
  };
  return (
    <section aria-label="Start a session" className="space-y-3">
      <div className="flex flex-wrap gap-3">
        <Field label="Agent" htmlFor="agent" className="w-44 max-sm:w-full">
          <Select id="agent" value={agent.id} onChange={(e) => setAgent(e.target.value)}>
            {view.agents.map((one) => (
              <option key={one.id} value={one.id}>
                {one.name}
                {one.installed ? "" : " (not installed)"}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Folder" htmlFor="folder" className="min-w-0 flex-1 max-sm:basis-full">
          <Select id="folder" value={folder} onChange={(e) => setFolder(e.target.value)}>
            {view.folders.map((one) => (
              <option key={one}>{one}</option>
            ))}
          </Select>
        </Field>
      </div>
      {agent.installed ? null : (
        <Notice tone="warn">
          {agent.name} is not in the server's PATH. Its makers give:{" "}
          <code className="font-mono break-all">{agent.install}</code>
        </Notice>
      )}
      <MessageBox
        label="What the agent should do"
        placeholder="What should it do?"
        send="Start"
        blocked={agent.installed ? null : `${agent.name} is not installed`}
        onSend={start}
        rows={3}
      />
      <p className={cn("text-xs", model ? "text-faint" : "text-warn")}>
        {model ? "It works with the model that is loaded now." : "No model is loaded, and an agent needs one that can call tools."}
      </p>
    </section>
  );
}
