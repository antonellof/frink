import { useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";
import { Field, Input } from "@/components/ui/field";
import { Window } from "@/components/ui/window";
import type { McpArgument } from "@/lib/mcp";

export type Asked = {
  title: string;
  server: string;
  about?: string;
  fields: readonly McpArgument[];
  onDone: (values: Record<string, string>) => void;
};

/** Asks for what a prompt or a resource needs to be told. */
export function McpForm({ asked, onClose, onClosed }: { asked: Asked; onClose: () => void; onClosed: () => void }) {
  const [values, setValues] = useState<Record<string, string>>({});
  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Window title={asked.title} className="max-w-md" onClosed={onClosed}>
        <form
          className="min-h-0 space-y-4 overflow-y-auto px-5 pb-5"
          onSubmit={(e) => {
            e.preventDefault();
            // A dialog is inside the message box's form for React.
            e.stopPropagation();
            onClose();
            // One left empty was not given.
            asked.onDone(Object.fromEntries(Object.entries(values).filter(([, value]) => value.trim())));
          }}
        >
          {asked.about ? <p className="text-sm break-words">{asked.about}</p> : null}
          <p className="text-xs break-words text-muted">What you write here goes to {asked.server}.</p>
          {asked.fields.map((field, i) => (
            <Field
              key={field.name}
              label={`${field.title ?? field.name}${field.required ? "" : " (optional)"}`}
              hint={field.description}
              htmlFor={`mcp-field-${i}`}
            >
              <Input
                id={`mcp-field-${i}`}
                autoFocus={i === 0}
                autoComplete="off"
                required={field.required}
                value={values[field.name] ?? ""}
                onChange={(e) => setValues({ ...values, [field.name]: e.target.value })}
              />
            </Field>
          ))}
          <div className="flex justify-end gap-2">
            <Button type="button" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" variant="primary">
              Add to the message
            </Button>
          </div>
        </form>
      </Window>
    </Dialog.Root>
  );
}
