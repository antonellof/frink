// A model's description, written by whoever published it.

import { useEffect, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { BookOpen, ExternalLink } from "lucide-react";
import Markdown, { defaultUrlTransform, type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { Button } from "@/components/ui/button";
import { Notice, Skeleton } from "@/components/ui/feedback";
import { Window } from "@/components/ui/window";
import { readme, readmeLink, repoPage } from "@/lib/hub";

/** Pictures are left out: they come from any address, which would learn who
 * reads this. `react-markdown` has no path for raw HTML, and must not get one. */
const components: Components = {
  img: ({ alt }) => (alt ? <span className="text-faint">[{alt}]</span> : null),
  a: ({ href, children }) =>
    href ? (
      <a href={href} target="_blank" rel="noopener noreferrer nofollow">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
};

function Text({ repo }: { repo: string }) {
  const [read, setRead] = useState<{ text?: string; error?: string }>({});
  useEffect(() => {
    const stop = new AbortController();
    readme(repo, stop.signal).then(
      (text) => setRead({ text }),
      (cause: Error) => !stop.signal.aborted && setRead({ error: cause.message }),
    );
    return () => stop.abort();
  }, [repo]);
  if (read.error) return <Notice tone="warn">{read.error}</Notice>;
  if (read.text === undefined) return <Skeleton className="h-40 w-full" />;
  if (!read.text) return <p className="text-sm text-muted">Its owner has not described it.</p>;
  return (
    <div className="aui-md text-sm">
      <Markdown
        skipHtml
        remarkPlugins={[remarkGfm]}
        urlTransform={(url) => defaultUrlTransform(readmeLink(repo, url) ?? "")}
        components={components}
      >
        {read.text}
      </Markdown>
    </div>
  );
}

export function ReadmeButton({ repo, name }: { repo: string; name: string }) {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>
        <Button variant="ghost" size="sm">
          <BookOpen />
          Description
        </Button>
      </Dialog.Trigger>
      <Window title={name} className="max-w-3xl">
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-5">
          <Text repo={repo} />
        </div>
        <p className="shrink-0 border-t border-line px-5 py-3 text-xs text-faint">
          Written by its publisher, without its pictures.{" "}
          <a href={repoPage(repo)} target="_blank" rel="noreferrer" className="link">
            See it on Hugging Face
            <ExternalLink className="ml-0.5 inline size-3" />
          </a>
        </p>
      </Window>
    </Dialog.Root>
  );
}
