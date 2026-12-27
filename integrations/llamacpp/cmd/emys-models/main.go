// Command emys-models lists llama-server route IDs without loading models.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"

	"github.com/tryemys/emys/v2/integrations/llamacpp"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	code := run(ctx, os.Args[1:], os.Stdout, os.Stderr)
	stop()
	os.Exit(code)
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	flags := flag.NewFlagSet("emys-models", flag.ContinueOnError)
	flags.SetOutput(stderr)
	baseURL := flags.String("llama-url", "", "llama-server base URL (required)")
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if flags.NArg() != 0 {
		fmt.Fprintf(stderr, "emys-models: unexpected argument %q\n", flags.Arg(0))
		return 2
	}
	if *baseURL == "" {
		fmt.Fprintln(stderr, "emys-models: -llama-url is required")
		return 2
	}

	client, err := llamacpp.New(*baseURL)
	if err != nil {
		fmt.Fprintf(stderr, "emys-models: %v\n", err)
		return 2
	}
	ids, err := client.ListModels(ctx)
	if err != nil {
		fmt.Fprintf(stderr, "emys-models: %v\n", err)
		if errors.Is(err, context.Canceled) {
			return 130
		}
		return 1
	}
	if len(ids) == 0 {
		fmt.Fprintln(stderr, "emys-models: llama-server reported no models")
	}
	for _, id := range ids {
		if _, err := fmt.Fprintln(stdout, id); err != nil {
			fmt.Fprintf(stderr, "emys-models: writing output: %v\n", err)
			return 1
		}
	}
	return 0
}
