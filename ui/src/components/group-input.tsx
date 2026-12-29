/** The store refuses a longer one. */
const MAX_GROUP = 60;

/** Names the group chats go in: one there is, a new one, or none. */
export function GroupInput({
  group = "",
  groups,
  onDone,
}: {
  group?: string;
  groups: readonly string[];
  /** With `null` when it was left alone. */
  onDone: (group: string | null) => void;
}) {
  return (
    <>
      <input
        autoFocus
        defaultValue={group}
        maxLength={MAX_GROUP}
        aria-label="Group"
        placeholder="Group, or nothing for none"
        list="chat-groups"
        onFocus={(e) => e.currentTarget.select()}
        onBlur={() => onDone(null)}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === "Enter") onDone(e.currentTarget.value.trim());
          if (e.key === "Escape") onDone(null);
        }}
        className="h-8 w-full rounded-lg border border-line-strong bg-raised px-2 text-sm outline-none"
      />
      <datalist id="chat-groups">
        {groups.map((name) => (
          <option key={name} value={name} />
        ))}
      </datalist>
    </>
  );
}
