// Your models: what is on the server's disk, which one answers, and how to
// give the memory back.

import { useState, useSyncExternalStore } from "react";
import { Link, useSearchParams } from "react-router";
import { Boxes, Eye, EyeOff, Info, Loader2, MessagesSquare, Search, Star } from "lucide-react";
import { ModelDetails } from "@/components/model-details";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { EmptyState, Skeleton } from "@/components/ui/feedback";
import { Input } from "@/components/ui/field";
import type { ModelEntry } from "@/lib/api";
import { fmtBytes, fmtInt, fmtParams, isNum } from "@/lib/format";
import { fileKindOf, isEmbedder, projectorFor } from "@/lib/model-files";
import { sortedModels, type LibrarySort } from "@/lib/model-list";
import { marks, onMarksChange, setMarks, toggled } from "@/lib/model-marks";
import type { Library } from "@/lib/use-library";
import { cn } from "@/lib/utils";
import { FitBar, ModelTile, Picker, Speed } from "@/screens/models/parts";

const SORTS: Record<LibrarySort, string> = {
  name: "By name",
  large: "Largest first",
  small: "Smallest first",
};

export function LibraryView({ library, onExplore }: { library: Library; onExplore: () => void }) {
  const { inventory, host, speeds } = library;
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<LibrarySort>("name");
  // In the address, so that the search can lead to one.
  const [params, setParams] = useSearchParams();
  const detailsId = params.get("model");
  const setDetailsId = (id: string | null) => setParams(id ? { model: id } : {}, { replace: true });
  const kept = useSyncExternalStore(onMarksChange, marks);

  if (!inventory)
    return (
      <div className="space-y-2">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} className="h-17 w-full rounded-xl" />
        ))}
      </div>
    );

  if (!inventory.models.length)
    return (
      <Card>
        <EmptyState
          icon={Boxes}
          title={inventory.model_dir ? "Start with a model" : "No model directory is configured"}
          action={
            inventory.model_dir ? (
              <Button variant="primary" onClick={onExplore}>
                Find a model
              </Button>
            ) : null
          }
        >
          {inventory.model_dir ? (
            <>
              There is none in <code className="font-mono">{inventory.model_dir}</code> yet. Download
              one, or put a <code className="font-mono">.gguf</code> file there.
            </>
          ) : (
            <>
              Set <code className="font-mono">FRINK_MODEL_PATH</code> or{" "}
              <code className="font-mono">FRINK_MODEL_DIR</code> and restart the server.
            </>
          )}
        </EmptyState>
      </Card>
    );

  const active = inventory.active ?? null;
  const shown = sortedModels(inventory.models, query, sort, active, kept.starred);
  const details = inventory.models.find((m) => m.id === detailsId);

  const row = (entry: ModelEntry) => {
    const kind = fileKindOf(entry);
    const projector = projectorFor(entry, inventory.models);
    const isActive = entry.id === active;
    const loading = library.loadingId === entry.id || entry.state === "loading";
    const starred = kept.starred.includes(entry.id);
    const hidden = kept.hidden.includes(entry.id);
    const facts = [
      entry.quant,
      isNum(entry.param_count) ? `${fmtParams(entry.param_count)} parameters` : null,
      isNum(entry.context_length) ? `${fmtInt(entry.context_length)} context` : null,
      projector ? "reads images" : null,
      kind === "projector" ? "image projector, loaded with its model" : null,
      isEmbedder(entry) ? "for embeddings" : null,
      kind === "other" ? "not a text model" : null,
    ].filter(Boolean);
    return (
      <li
        key={entry.id}
        className={cn(
          "flex flex-wrap items-center gap-x-4 gap-y-3 rounded-xl border bg-raised px-4 py-3",
          isActive ? "border-ink/60" : "border-line",
        )}
      >
        <ModelTile name={entry.id} />
        <div className="min-w-48 flex-1">
          <div className="flex items-center gap-2">
            <button
              type="button"
              title={entry.path}
              className="truncate text-left text-sm font-medium hover:underline"
              onClick={() => setDetailsId(entry.id)}
            >
              {entry.id}
            </button>
            {isActive ? <Badge tone="ok">loaded</Badge> : null}
            {entry.state === "error" ? (
              <Badge tone="err" title={entry.error ?? undefined}>
                {entry.incomplete ? "incomplete" : "error"}
              </Badge>
            ) : null}
          </div>
          <p className="truncate text-xs text-faint">
            {entry.incomplete
              ? `${entry.error ?? "incomplete"}. Download it again, or delete it under ⓘ`
              : facts.join(" · ")}
          </p>
        </div>
        {kind === "model" && !entry.incomplete ? (
          <>
            {isEmbedder(entry) ? null : (
              <Speed name={entry.id} bytes={entry.size_bytes} speeds={speeds} />
            )}
            <FitBar bytes={entry.size_bytes} host={host} />
          </>
        ) : null}
        <span className="w-16 text-right text-sm tabular-nums">{fmtBytes(entry.size_bytes)}</span>
        <div className="flex items-center gap-1">
          {kind === "model" ? (
            <Button
              variant="ghost"
              size="iconSm"
              aria-pressed={starred}
              aria-label={`Star ${entry.id}`}
              title="Starred models come first in the chat's menu"
              onClick={() => setMarks(toggled(marks(), "starred", entry.id))}
            >
              <Star className={cn(starred && "fill-current text-ink")} />
            </Button>
          ) : null}
          {kind === "model" && !isActive ? (
            <Button
              variant="ghost"
              size="iconSm"
              aria-pressed={hidden}
              aria-label={`Hide ${entry.id} from the chat's menu`}
              title={hidden ? "Hidden from the chat's menu. Press to show it" : "Hide from the chat's menu"}
              onClick={() => setMarks(toggled(marks(), "hidden", entry.id))}
            >
              {hidden ? <EyeOff /> : <Eye />}
            </Button>
          ) : null}
          <Button
            variant="ghost"
            size="iconSm"
            aria-label={`About ${entry.id}`}
            title="About this file"
            onClick={() => setDetailsId(entry.id)}
          >
            <Info />
          </Button>
        </div>
        {isActive ? (
          <div className="flex gap-2">
            <Button size="sm" onClick={library.unload} title="Give the memory back without loading another">
              Unload
            </Button>
            <Button size="sm" variant="primary" asChild>
              <Link to="/ui/chat">
                <MessagesSquare />
                Chat
              </Link>
            </Button>
          </div>
        ) : kind === "model" && !entry.incomplete ? (
          <Button
            size="sm"
            disabled={library.loadingId !== null || inventory.models.some((m) => m.state === "loading")}
            onClick={() => void library.load(entry.id)}
            title="Load it for everyone this server answers"
          >
            {loading ? <Loader2 className="animate-spin" /> : null}
            Load
          </Button>
        ) : null}
      </li>
    );
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <div className="relative min-w-56 flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-faint" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search your models by name, quantization or family"
            aria-label="Search your models"
            className="pl-9"
          />
        </div>
        <Picker label="Order" value={sort} onChange={setSort}>
          {Object.entries(SORTS).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </Picker>
      </div>
      {shown.length ? (
        <ul className="space-y-2">{shown.map(row)}</ul>
      ) : (
        <Card>
          <EmptyState icon={Search} title={`Nothing here matches “${query.trim()}”`} />
        </Card>
      )}
      <p className="text-xs text-faint">
        Loading a model changes it for everyone this server answers. An answer being written
        finishes on the model it began with.
        {inventory.model_dir ? (
          <>
            {" "}
            Files are in <code className="font-mono">{inventory.model_dir}</code>.
          </>
        ) : null}
      </p>
      {details ? (
        <ModelDetails
          entry={details}
          models={inventory.models}
          isActive={details.id === active}
          onDelete={() => {
            setDetailsId(null);
            void library.remove(details);
          }}
          onClose={() => setDetailsId(null)}
        />
      ) : null}
    </div>
  );
}
