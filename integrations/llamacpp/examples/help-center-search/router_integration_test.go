//go:build integration

package main

import (
	"os"
	"testing"

	"github.com/tryemys/emys/v2/integrations/llamacpp"
)

func TestRouterIndexCompatibility(t *testing.T) {
	base := os.Getenv("LLAMA_ROUTER_URL")
	if base == "" {
		t.Skip("set LLAMA_ROUTER_URL as described in the llama.cpp adapter README")
	}
	api := testAPI(t, base)
	bge, err := api.Embedding(t.Context(), llamacpp.ModelConfig{Model: "bge-m3"})
	if err != nil {
		t.Fatal(err)
	}
	bgePath := createHelpIndex(t, bge)
	nomic, err := api.Embedding(t.Context(), llamacpp.ModelConfig{
		Model:          "nomic-embed-text",
		DocumentPrefix: "search_document: ", QueryPrefix: "search_query: ",
	})
	if err != nil {
		t.Fatal(err)
	}
	nomicPath := createHelpIndex(t, nomic)
	checkHelpIndex(t, bgePath, bge, nomic)
	checkHelpIndex(t, nomicPath, nomic, bge)
}
