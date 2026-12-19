# nodes.sh FRINK DUMPER OUT : frink against libllama, node by node, f16 cache
for n in cohere2 cohere2_pattern; do for fa in 1 0; do for t in 3,7,11,19,23,5 3; do
  o="$3/${n}_fa${fa}_${#t}"; mkdir -p "$o"
  LLAMA_LOGITS_FLASH_ATTN=$fa "$1" parity -m crates/frink-models/tests/fixtures/${n}_tiny.gguf --dumper "$2" --tokens $t --decode-steps 8 --dump-tensors "$o" --dump-logits "$o/logits" > "$o/table.txt" 2>&1
done; done; done
