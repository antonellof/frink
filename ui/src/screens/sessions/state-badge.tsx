import { Badge } from "@/components/ui/badge";
import type { AgentState } from "@/lib/agent-sessions";

const WORDS: Record<AgentState, string> = {
  starting: "starting",
  idle: "waits for a message",
  working: "at work",
  waiting: "waits for your answer",
  ended: "ended",
};

export function StateBadge({ state }: { state: AgentState }) {
  const tone = state === "waiting" ? "warn" : state === "ended" ? "neutral" : "strong";
  return <Badge tone={tone}>{WORDS[state] ?? state}</Badge>;
}
