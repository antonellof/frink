import type { Offer } from "@/lib/mcp-servers";

/** What the servers offer of one kind, under each one's name. */
export function McpList<T extends { name: string; title?: string; description?: string }>({
  offers,
  onPick,
}: {
  offers: readonly Offer<T>[];
  onPick: (offer: Offer<T>, item: T) => void;
}) {
  return offers.map((offer) => (
    <section key={offer.server.id} aria-label={offer.server.name} className="border-t border-line py-1.5">
      <h3 className="truncate px-2.5 pb-1 text-2xs font-medium text-faint">{offer.server.name}</h3>
      {offer.listed.error ? <p className="px-2.5 text-xs text-err">{offer.listed.error}</p> : null}
      {offer.listed.items.map((item, i) => (
        <button
          key={i}
          type="button"
          className="block w-full rounded-lg px-2.5 py-1.5 text-left text-sm hover:bg-inset"
          onClick={() => onPick(offer, item)}
        >
          <span className="block font-medium break-words">{item.title ?? item.name}</span>
          <span className="line-clamp-2 text-xs break-words text-faint">{item.description}</span>
        </button>
      ))}
    </section>
  ));
}
