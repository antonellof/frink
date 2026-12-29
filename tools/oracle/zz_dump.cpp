#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
static bool cb(ggml_tensor*t,bool ask,void*){ if(ask) return true; if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)) return true;
 std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t,v.data(),0,v.size()*4);
 printf("%s|%s|%lld,%lld,%lld|",t->name,ggml_op_name(t->op),t->ne[0],t->ne[1],t->ne[2]); for(float f:v){unsigned u;memcpy(&u,&f,4);printf("%08x ",u);} puts(""); return true;}
int main(int c,char**v){ llama_log_set([](ggml_log_level,const char*,void*){},nullptr); llama_backend_init(); auto mp=llama_model_default_params(); mp.n_gpu_layers=0; auto*m=llama_model_load_from_file(v[1],mp); auto cp=llama_context_default_params(); cp.n_ctx=64; cp.cb_eval=cb; cp.n_threads=cp.n_threads_batch=atoi(getenv("T")?getenv("T"):"1"); cp.type_k=cp.type_v=GGML_TYPE_F32; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; auto*x=llama_init_from_model(m,cp); std::vector<llama_token> t; for(int i=2;i<c;i++)t.push_back(atoi(v[i])); auto b=llama_batch_get_one(t.data(),t.size()); llama_decode(x,b);}
