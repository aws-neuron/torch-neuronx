# Review instructions: build and release tooling

Perspectives: `ci-security`.

## What Important means here

- A subprocess call with interpolated user input and `shell=True`.
- A command log that can print a token that the command carries as an argument.
- A release step that reports success when an upload fails.
