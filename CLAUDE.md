# Operating rules for this project

- Secrets (API keys, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT) go in .env,
  never as notebook constants. Everything else undecided (model name,
  temperature, embedding model, vector store, retry caps) is an UPPERCASE
  notebook constant set to "_____" — don't invent a default partway
  through the build; ask me or leave the placeholder.
- Ask before: changing the state schema shape, skipping tests for a node,
  choosing a default model/provider.
- Write pytest tests alongside each node as you build it, not after.