import { useParams } from "react-router";
import { KeyRound, PowerOff } from "lucide-react";
import { Page, PageHeader } from "@/components/page";
import { CopyButton } from "@/components/ui/copy-button";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { isFramed } from "@/lib/agent-secret";
import type { AgentsOffer } from "@/lib/agent-sessions";
import { DOCS_URL } from "@/lib/screens";
import { useAgentsWatched } from "@/lib/use-agents";
import { SessionList } from "@/screens/sessions/session-list";
import { SessionView } from "@/screens/sessions/session-view";

/** Coding agents that the server runs in a project's folder. */
export function SessionsScreen() {
  const { sessionId } = useParams();
  const offer = useAgentsWatched();
  if (isFramed())
    return (
      <Page className="max-w-4xl">
        <PageHeader title="Coding agents" />
        <EmptyState icon={PowerOff} title="Not inside another page">
          Another page shows Studio inside itself and could lay something over a question. Open Studio in a tab of its
          own.
        </EmptyState>
      </Page>
    );
  if (offer.state === "on")
    return sessionId ? (
      <SessionView key={sessionId} id={sessionId} offer={offer} />
    ) : (
      <SessionList offer={offer} />
    );
  return (
    <Page className="max-w-4xl">
      <PageHeader title="Coding agents" />
      {offer.state === "unknown" ? <Skeleton className="h-64" /> : <Closed offer={offer} />}
    </Page>
  );
}

/** Where the server expects Studio when nobody tells it another place. */
const USUAL = ["http://localhost:5173", "http://127.0.0.1:5173"];

function Closed({ offer }: { offer: Extract<AgentsOffer, { state: "off" | "locked" }> }) {
  const { origin } = window.location;
  const command = `frink serve -m model.gguf --agent-dir ~/code/my-project${
    USUAL.includes(origin) ? "" : ` --cors-origins ${origin}`
  }`;
  const off = offer.state === "off";
  return (
    <EmptyState
      icon={off ? PowerOff : KeyRound}
      title={off ? "This server runs no coding agents" : "This page cannot use the server's coding agents"}
    >
      <div className="space-y-3 text-sm text-muted">
        <p>{offer.why}</p>
        <p>
          {off
            ? "Start it in a terminal with the folder of a project. It then prints a link that opens this page."
            : "The server prints the link in its terminal when it starts, and it is new each time. It was started like this:"}
        </p>
        <div className="flex items-center gap-2 rounded-lg border border-line bg-sunken py-1.5 pr-1.5 pl-3 text-left">
          <code className="min-w-0 flex-1 font-mono text-code break-words text-fg">{command}</code>
          <CopyButton getText={() => command} label="Copy the command" />
        </div>
        <p>
          <a href={`${DOCS_URL}reference/agent-sessions/`} target="_blank" rel="noreferrer" className="link">
            What this allows, and what it does not protect from
          </a>
        </p>
      </div>
    </EmptyState>
  );
}
