# Third-party components

Document timestamp: 2026-12-02 Asia/Shanghai  
Status: Source attribution  
Scope: Engine snapshot, worker overlays and external data.

The bundled engine runtime and SGLang-derived overlays are based on [SGLang commit e00930c](https://github.com/sgl-project/sglang/tree/e00930c5489053f26d86b179cee0d087f846acbb). See [the SGLang Apache 2.0 license](licenses/SGLang.txt) and the headers in the relevant files. The TP8 HiCache overlays modify scheduler, cache and Triton paths. `vendor/seal.json` records the engine archive fingerprint and the four original worker fingerprints.

Dependencies installed by the container build use their respective licenses. Model weights and AgentX trace inputs are acquired separately from their publishers. Historical request and output records are kept outside this repository.
