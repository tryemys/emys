# llama.cpp embeddings

Create one `llamacpp.Client` per `llama-server` and reuse it across goroutines.
Each call to `Client.Embedding` returns an independent
[`embedding.Client`](../../pkg/embedding) bound to one model. Keep a separate
index per model. The adapter ships in the same Go module as
[Emys](../../readme.md#quickstart).

1. [Start llama-server](#starting-llama-server) or use an existing server.
2. [Choose a model](#choosing-a-model) by its exact route ID.
3. [Configure prefixes](#model-configuration) if the model requires them.

Upgrading? See [model identity and existing indexes](#model-identity-and-existing-indexes).

## Starting llama-server

If the server is already running, skip to [Choosing a model](#choosing-a-model).
On the inference machine you need a compatible `llama-server` build with
embedding support and a GGUF embedding model. A remote Go client only needs
network access. See the [official server guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
for installation, `--alias`, Router Mode and `/v1/models`.

On macOS, install the binary with [Homebrew](https://formulae.brew.sh/formula/llama.cpp).
This does not download any models.

```sh
brew install llama.cpp
llama-server --version
llama-server --help
```

Choose **one** of the following commands for port 8080. Both use `--embedding`
for embedding requests and `--offline` to prevent network downloads. Neither
requires `models.ini`. Keep the server running for indexing and search.

### Router Mode

Recommended for the demo and benchmarks, even with one model. Put one or
more GGUF files directly in the server's model directory, for example:

```text
$HOME/models/
  bge-m3.gguf
  nomic-embed-text-v1.5.f16.gguf
```

Use `--models-dir` instead of `-m`:

```sh
llama-server --models-dir "$HOME/models" --models-max 1 \
  --embedding --offline --host 127.0.0.1 --port 8080
```

`--models-max 1` allows one model in memory at a time, even when the router
lists many routes. The first request can load weights from disk and evict
another model. Increase the limit if memory permits. With `--no-models-autoload`,
the operator must load the route before use, including after eviction.

After adding a GGUF, restart the server and list the routes again. Correct
missing paths on the server. Emys neither searches for nor downloads weights.

### Direct server

For a fixed model or a direct performance baseline, start with `-m` and a
short `--alias`. Without an alias the ID can be a filesystem path.

```sh
llama-server -m "$HOME/models/bge-m3.gguf" --alias bge-m3 \
  --embedding --offline --host 127.0.0.1 --port 8080
```

For a fair comparison, use the same GGUF, slot context, batch settings and
concurrency. Measure cold loading separately from requests to a resident model.

### Remote server over SSH

The commands above listen on loopback. With SSH configured and `mac-mini.local`
resolvable, run this on the client to forward the port without exposing it:

```sh
ssh -N -L 127.0.0.1:18080:127.0.0.1:8080 mac-mini.local
```

Keep the tunnel open and use `http://127.0.0.1:18080` as `baseURL`. If you
already have a secure network endpoint, use it directly. Do not pass a bind
address such as `0.0.0.0` or a server filesystem path to the client.

## Choosing a model

`Client.ListModels` makes one `GET /v1/models` and returns IDs in server order.
Use the final server URL: redirects are reported as errors.
It lists unloaded routes without loading them. A listed route may not support
embeddings. If you already know the ID, skip listing and call `Client.Embedding`.

```go
package main

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/tryemys/emys/v2/integrations/llamacpp"
)

func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	api, err := llamacpp.New("http://127.0.0.1:8080")
	if err != nil {
		log.Fatal(err)
	}
	ids, err := api.ListModels(ctx)
	if err != nil {
		log.Fatal(err)
	}
	for _, id := range ids {
		fmt.Println(id)
	}
}
```

The `emys-models` command requires `-llama-url` and prints one ID per line.
It sets no request timeout. Press Ctrl+C to cancel. From the Emys repository root:

```sh
go run ./integrations/llamacpp/cmd/emys-models -llama-url http://127.0.0.1:8080
```

From a module already pinned to an Emys version containing the command:

```sh
go run github.com/tryemys/emys/v2/integrations/llamacpp/cmd/emys-models -llama-url http://127.0.0.1:8080
```

Copy the **entire ID** into `ModelConfig.Model`. Preserve case, namespace, tags,
dots, version and quantization. Never add or remove `.gguf`, URL-encode the ID
or use a configuration filename. `Model` can be omitted for a single route.
With multiple routes it is required. `client.Model().ID` and the index use
the exact ID returned by the server.

The direct example uses `bge-m3`. On llama-server build **13368** (`7b923e60a`),
we verified directory listing with autoload disabled: `nomic-embed-text-v1.5.f16.gguf`
at the root appeared as `nomic-embed-text-v1.5.f16`, while `encoder/weights.gguf`
appeared as `encoder`. This is [server implementation behavior](https://github.com/ggml-org/llama.cpp/blob/master/common/preset.cpp#L1827-L1984),
not a client naming rule or a guarantee of embedding compatibility. Always use
the actual ID returned by your server. Changing it changes the fingerprint.

## Model configuration

`llamacpp.New(baseURL)` validates the required HTTP(S) URL without contacting
the server. It creates one reusable HTTP client with redirects disabled.
Use a context deadline to bound the operation; the adapter sets no overall
request timeout.

Use the same server client for listing and binding multiple routes. Pass a
`ModelConfig` to `Embedding` for each one. The adapter does not read files
or infer prefixes from the model name.

Use this example if the router lists `nomic-embed-text-v1.5.f16`. For the
direct BGE server, use `llamacpp.ModelConfig{Model: "bge-m3"}` instead.

```go
package main

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/tryemys/emys/v2/integrations/llamacpp"
)

func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	api, err := llamacpp.New("http://127.0.0.1:8080")
	if err != nil {
		log.Fatal(err)
	}
	client, err := api.Embedding(ctx, llamacpp.ModelConfig{
		Model:          "nomic-embed-text-v1.5.f16",
		DocumentPrefix: "search_document: ",
		QueryPrefix:    "search_query: ",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(client.Model().ID, client.Model().Revision)
}
```

Preserve trailing spaces in both prefixes. Leave them empty for models that
do not require them. Pass unprefixed documents and queries to the semantic
service: the pipeline applies each prefix once. Raw `Embed` sends inputs
unchanged. Reuse the bound client for indexing and search.

For a complete search with the `bge-m3` route, run the
[help-center example](examples/help-center-search/main.go) from the repository root:

```sh
go run ./integrations/llamacpp/examples/help-center-search
```

`Embedding` reads `/v1/models` once for a ready model. For a cold route or incomplete
runtime metadata, it may embed `["."]` once and repeat the lookup to verify
the route, vector width and slot context. Allow time for loading, including on
later `Embed` calls after eviction. `Embed` reuses the route without discovery.

## Model identity and existing indexes

`Embedding` sets `client.Model().Revision` once to `meta:v1:` plus the lowercase
SHA-256 of a fixed JSON object. Its fields, in order, are the raw route `id`
and these values from the selected `/v1/models` entry's `meta`:

| Field | Required value |
|---|---|
| `vocab_type` | Integer ≥ 0 |
| `n_vocab`, `n_ctx_train`, `n_embd` | Positive integers |
| `n_params`, `size` | Positive unsigned 64-bit integers |
| `ftype` | Nonblank format string |

`Dimensions` comes from `n_embd`. `ContextTokens` uses the working slot's
`n_ctx`, never `n_ctx_train`. Both direct and routed servers must report
positive `n_embd` and `n_ctx`. If either field is missing, `Embedding` probes
once and checks the new response. If metadata is still incomplete, check
`/v1/models` and upgrade llama-server.

`service.Open` checks the stored model against the new client. Indexes with
the old `llama.cpp/` ID prefix or a different revision must be rebuilt. Slot context
and both prefixes are checked independently of the fingerprint. Rebuild an
incompatible index in a new directory. Keep the previous application and
index together for rollback.

The fingerprint covers metadata, **not weight contents**. Replacing weights,
pooling or tokenization without changing these fields can go undetected.
An active client does not monitor the server. For planned replacements,
use a new route ID, call `Embedding` again and rebuild the index.

## Additional examples

### Slot and batch sizing

For a direct BGE server, this optional configuration allocates 4,096 tokens
per sequence (98,304 total / 24 slots). Each input, including prefixes and
special tokens, must fit the model and physical batch limits.

```sh
llama-server -m "$HOME/models/bge-m3.gguf" --alias bge-m3 \
  --embedding --offline --host 127.0.0.1 --port 8080 \
  --parallel 24 --ctx-size 98304 --batch-size 4096 --ubatch-size 4096
```

### Router integration tests

Use a dedicated router with IDs `bge-m3` (1,024 dimensions) and
`nomic-embed-text` (768 dimensions), both with 2,048 tokens per slot.
For example, put the two GGUFs in separate subdirectories named for these
IDs on a build that uses directory names. Verify the IDs before testing.

```sh
LLAMA_ROUTER_URL=http://127.0.0.1:8080 go test -tags integration -count=1 ./integrations/llamacpp/...
```

### Local integration before release

For [emys-demo](https://github.com/tryemys/emys-demo) or
[emys-benchmark](https://github.com/tryemys/emys-benchmark), set `EMYS` and
`CONSUMER` to absolute checkout paths. Use a temporary workspace to test the
local version without changing either module's dependencies:

```sh
(
  set -e
  work=$(mktemp -d)
  trap 'rm -f "$work/go.work" "$work/go.work.sum"; rmdir "$work"' EXIT
  cd "$work"
  GOWORK=off go work init "$EMYS" "$CONSUMER"
  export GOWORK="$work/go.work"
  cd "$CONSUMER"
  go list -m -f '{{.Dir}}' github.com/tryemys/emys/v2
  go test ./...
)
```
