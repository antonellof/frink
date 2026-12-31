import { useEffect, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Trash2, X } from "lucide-react";
import { Confirm } from "@/components/ui/confirm";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { getJson, routes, type ModelEntry } from "@/lib/api";
import { fmtBytes, fmtInt, fmtParams, isNum } from "@/lib/format";
import { projectorFor } from "@/lib/model-files";

/** What `GET /props` says about the model that is loaded. */
type Props = {
  model_alias?: string;
  modalities?: Record<string, boolean>;
  default_generation_settings?: { n_ctx?: number };
  chat_template?: string;
  bos_token?: string;
  eos_token?: string;
};

/** Everything known about a model: from its file, and from the server when
 * it is the loaded one. */
export function ModelDetails({
  entry,
  models,
  isActive,
  onDelete,
  onClose,
}: {
  entry: ModelEntry;
  models: readonly ModelEntry[];
  isActive: boolean;
  onDelete: () => void;
  onClose: () => void;
}) {
  const [deleting, setDeleting] = useState(false);
  const [props, setProps] = useState<Props | null>(null);
  useEffect(() => {
    if (!isActive) return;
    let live = true;
    getJson<Props>(routes.props).then(
      (answer) => live && setProps(answer),
      () => {
        /* the file's own facts are still shown */
      },
    );
    return () => {
      live = false;
    };
  }, [isActive]);

  const projector = projectorFor(entry, models);
  const reads = Object.entries(props?.modalities ?? {}).flatMap(([kind, on]) => (on ? kind : []));
  const context = props?.default_generation_settings?.n_ctx;
  const facts: [string, string | null | undefined][] = [
    ["File", entry.path],
    ["From", entry.source && `${entry.source.repo}/${entry.source.file}`],
    ["Name inside the file", props?.model_alias],
    ["Architecture", entry.arch],
    ["Quantisation", entry.quant],
    ["Parameters", isNum(entry.param_count) ? fmtParams(entry.param_count) : null],
    ["On disk", isNum(entry.size_bytes) ? fmtBytes(entry.size_bytes) : null],
    ["In memory", isNum(entry.resident_bytes) ? fmtBytes(entry.resident_bytes) : null],
    ["Trained context", isNum(entry.context_length) ? `${fmtInt(entry.context_length)} tokens` : null],
    ["Context in use", isNum(context) ? `${fmtInt(context)} tokens` : null],
    ["Image projector", projector?.id],
    ["Reads", reads.length ? ["text", ...reads].join(", ") : null],
    ["First and last token", props && [props.bos_token, props.eos_token].filter(Boolean).join("  ")],
    ["Error", entry.error],
  ];

  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/50" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100dvh-2rem)] w-[min(44rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 flex-col gap-4 overflow-y-auto rounded-2xl border border-line bg-raised p-5 shadow-pop outline-none"
        >
          <div className="flex items-start gap-2">
            <Dialog.Title className="min-w-0 flex-1 font-mono text-sm font-medium break-all">
              {entry.id}
            </Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          <dl className="grid grid-cols-[minmax(7rem,auto)_1fr] gap-x-4 gap-y-1.5 text-sm">
            {facts.map(([name, value]) =>
              value ? (
                <div key={name} className="contents">
                  <dt className="text-muted">{name}</dt>
                  <dd className="min-w-0 break-all">{value}</dd>
                </div>
              ) : null,
            )}
          </dl>
          {props?.chat_template ? (
            <details>
              <summary className="cursor-pointer text-sm text-muted">Chat template</summary>
              <div className="relative mt-2">
                <pre className="max-h-72 overflow-auto rounded-lg border border-line bg-sunken p-3 pr-12 font-mono text-2xs">
                  {props.chat_template}
                </pre>
                <span className="absolute top-2 right-2">
                  <CopyButton getText={() => props.chat_template ?? ""} label="Copy the template" />
                </span>
              </div>
            </details>
          ) : null}
          {isActive ? null : (
            <div className="flex flex-wrap items-center gap-3">
              <p className="min-w-48 flex-1 text-xs text-faint">
                Load it to see its chat template and the context in use.
              </p>
              {/\.gguf$/i.test(entry.path ?? "") ? (
                <Button
                  size="sm"
                  className="text-err"
                  title="Delete it from the server's disk"
                  onClick={() => setDeleting(true)}
                >
                  <Trash2 />
                  Delete
                </Button>
              ) : null}
            </div>
          )}
          <Confirm
            open={deleting}
            title="Delete this model?"
            onConfirm={onDelete}
            onClose={() => setDeleting(false)}
          >
            <strong className="font-medium text-fg">{entry.id}</strong>
            {isNum(entry.size_bytes) ? `, ${fmtBytes(entry.size_bytes)},` : ""} is deleted from the server's disk. To have
            it again, it has to be downloaded again.
          </Confirm>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
