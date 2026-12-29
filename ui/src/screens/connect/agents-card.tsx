import { useEffect, useState } from "react";
import { ChevronDown, Search } from "lucide-react";
import { SectionTitle } from "@/components/page";
import { CopyButton } from "@/components/ui/copy-button";
import { Notice } from "@/components/ui/feedback";
import { Input } from "@/components/ui/field";
import { AGENT_CONTEXT, AGENTS } from "@/lib/agents";
import { getJson, routes } from "@/lib/api";
import { fmtInt } from "@/lib/format";
import { DOCS_URL } from "@/lib/screens";
import { cn } from "@/lib/utils";
import { Monogram } from "@/screens/models/parts";

/** Apps and agents, each with the text that connects it. */
export function AgentsCard({ base, model, apiKey }: { base: string; model: string; apiKey: string }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const [context, setContext] = useState<number | null>(null);
  useEffect(() => {
    let live = true;
    getJson<{ default_generation_settings?: { n_ctx?: number } }>(routes.props).then(
      (props) => live && setContext(props.default_generation_settings?.n_ctx ?? null),
      () => live && setContext(null),
    );
    return () => {
      live = false;
    };
  }, [base, model]);

  const target = { base, model, key: apiKey, context };
  const needle = query.trim().toLowerCase();
  const shown = AGENTS.filter((a) => `${a.name} ${a.about}`.toLowerCase().includes(needle));

  return (
    <section className="space-y-3">
      <SectionTitle
        actions={
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-faint" />
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search"
              aria-label="Search apps and agents"
              className="w-48 pl-9"
            />
          </div>
        }
      >
        Apps and agents
      </SectionTitle>
      {context !== null && context < AGENT_CONTEXT ? (
        <Notice tone="warn">
          The model has {fmtInt(context)} tokens of context here. A coding agent's own instructions
          are often longer: load a model with more, or start the server with a larger{" "}
          <code className="font-mono">-c</code>.
        </Notice>
      ) : null}
      <ul className="space-y-2">
        {shown.map((agent) => {
          const isOpen = open === agent.id;
          const text = agent.setup(target);
          return (
            <li key={agent.id} className="rounded-xl border border-line bg-raised">
              <button
                type="button"
                aria-expanded={isOpen}
                onClick={() => setOpen(isOpen ? null : agent.id)}
                className="flex w-full items-center gap-4 rounded-xl px-4 py-3 text-left hover:bg-inset/40"
              >
                <Monogram name={agent.name} />
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-medium">{agent.name}</span>
                  <span className="block truncate text-xs text-faint">{agent.about}</span>
                </span>
                <span className="text-xs text-muted">Set up</span>
                <ChevronDown className={cn("size-4 text-faint transition-transform", isOpen && "rotate-180")} />
              </button>
              {isOpen ? (
                <div className="space-y-2 border-t border-line px-4 py-3">
                  <div className="flex items-center gap-2">
                    <p className="flex-1 text-xs text-muted">
                      {agent.file ? (
                        <>
                          Put this in <span className="font-mono">{agent.file}</span>
                        </>
                      ) : (
                        "Run this in a terminal"
                      )}
                    </p>
                    <CopyButton getText={() => text} label={`Copy the setup for ${agent.name}`} showLabel />
                  </div>
                  <pre className="overflow-x-auto rounded-lg border border-line bg-sunken p-3 font-mono text-code leading-relaxed">
                    <code>{text}</code>
                  </pre>
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
      {shown.length ? null : (
        <p className="text-sm text-muted">
          None of that name. Most tools take the settings under “An editor or an app”.
        </p>
      )}
      <p className="text-xs text-faint">
        Agents need a model that can call tools. More in the{" "}
        <a href={`${DOCS_URL}AGENTS_COOKBOOK`} target="_blank" rel="noreferrer" className="link">
          guide to agents
        </a>
        .
      </p>
    </section>
  );
}
