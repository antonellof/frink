import { Card, CardBody, CardHeader, CardTitle } from "@/components/ui/card";
import { CopyButton } from "@/components/ui/copy-button";
import { startCommands } from "@/lib/agents";

/** The command that opens each coding agent on the loaded model. */
export function StartCard({ base, model, hasKey }: { base: string; model: string; hasKey: boolean }) {
  const commands = startCommands(base);
  if (!commands.length) return null;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Start a coding agent</CardTitle>
      </CardHeader>
      <CardBody className="space-y-3">
        <p className="text-xs text-faint">
          Run one of these in your project's folder, in a terminal on this computer. It opens the
          agent on the loaded model, <code className="font-mono">{model}</code>, and leaves your own settings as they are.
          {hasKey ? (
            <>
              {" "}
              Put the server's key in <code className="font-mono">FRINK_API_KEY</code> first.
            </>
          ) : null}
        </p>
        <ul className="space-y-2">
          {commands.map(({ id, name, command }) => (
            <li key={id} className="flex items-center gap-3">
              <span className="w-24 shrink-0 text-sm">{name}</span>
              <code className="min-w-0 flex-1 overflow-x-auto rounded-lg border border-line bg-sunken px-3 py-1.5 font-mono text-code">
                {command}
              </code>
              <CopyButton getText={() => command} label={`Copy the command for ${name}`} />
            </li>
          ))}
        </ul>
      </CardBody>
    </Card>
  );
}
