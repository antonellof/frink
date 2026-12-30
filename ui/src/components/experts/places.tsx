import type { ComponentType, ReactNode } from "react";
import { ArrowRight, Cpu, Gpu, HardDrive, MemoryStick } from "lucide-react";
import { Progress } from "@/components/ui/progress";
import { places, type Activity } from "@/lib/experts";
import { cn } from "@/lib/utils";

/** Where the model's parts are: disk, memory, and what computes. */
export function ExpertsPlaces({ activity, at, wide }: { activity: Activity; at: number; wide: boolean }) {
  const { disk, memory, cpu, gpu, gpuMemory, rate } = places(activity, at);
  const arrow = (down: boolean) => (
    <ArrowRight aria-hidden className={cn("size-4 shrink-0 self-center text-faint", down && "rotate-90")} />
  );
  return (
    <section aria-label="Where the model is" className={cn("flex gap-1.5", !wide && "flex-col")}>
      <div className={cn("flex min-w-0 gap-1.5", wide && "flex-[2.6]")}>
        <Place icon={HardDrive} title="Disk" className="flex-1">
          {disk.amount ? <p className="font-mono text-fg">{disk.amount}</p> : null}
          <p>{disk.note}</p>
          {rate ? (
            <p>
              Now <span className="font-mono text-fg">{rate}</span>
            </p>
          ) : null}
        </Place>
        {arrow(false)}
        <Place icon={MemoryStick} title={memory.title} className="flex-[1.7]">
          {memory.share === null ? null : (
            <Progress fraction={memory.share} label="Room set aside for experts in use" className="my-1.5" />
          )}
          {memory.lines.map((line) => (
            <p key={line}>{line}</p>
          ))}
        </Place>
      </div>
      {arrow(!wide)}
      <div className={cn("grid gap-1.5", wide ? "flex-[1.2]" : "grid-cols-2")}>
        <Place icon={Cpu} title="CPU">
          <p>{cpu}</p>
        </Place>
        <Place icon={Gpu} title="GPU">
          <p>{gpu}</p>
          {gpuMemory ? <p>It has memory of its own; how much is used is not reported</p> : null}
        </Place>
      </div>
    </section>
  );
}

function Place({
  icon: Icon,
  title,
  className,
  children,
}: {
  icon: ComponentType<{ className?: string }>;
  title: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cn("min-w-0 rounded-lg border border-line bg-raised px-2.5 py-2 text-xs text-muted", className)}>
      <h3 className="flex items-center gap-1.5 font-medium text-fg">
        <Icon className="size-3.5 shrink-0" />
        {title}
      </h3>
      <div className="mt-1 space-y-0.5">{children}</div>
    </div>
  );
}
