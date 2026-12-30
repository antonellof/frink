import { modelName } from "@/lib/model-name";
import { cn } from "@/lib/utils";

const TAG = "shrink-0 rounded-full border border-line-strong px-1.5 font-mono text-2xs leading-4";

/** A model's name, with its size, kind and quant as small tags. `short` is the
 * name and the size alone, where there is little room; pointing at it says all. */
export function ModelLabel({
  id,
  quant = false,
  short = false,
  className,
}: {
  id: string;
  quant?: boolean;
  short?: boolean;
  className?: string;
}) {
  const model = modelName(id);
  return (
    <span className={cn("flex min-w-0 items-center gap-1", className)} title={id}>
      <span className="truncate font-medium">{model.name}</span>
      {model.size ? <span className={cn(TAG, "bg-inset")}>{model.size}</span> : null}
      {quant && model.quant ? <span className={cn(TAG, "bg-inset")}>{model.quant}</span> : null}
      {(short ? [] : model.tags.slice(0, 2)).map((tag) => (
        <span key={tag} className={cn(TAG, "hidden max-w-28 truncate sm:inline")}>
          {tag}
        </span>
      ))}
    </span>
  );
}
