# CLAUDE.md

## Working

- Ask whenever not sure.
- Regenerate generated files (_e.g._ `uv.lock`) with their commands.
- Leave parameters at their defaults unless there is a significant reason not to.
- No no-ops: passing a parameter its default, redeclaring a type a value already has, or guarding a case that cannot happen. Typing constants is fine.
- No hand-rolling: if appropriate, use library rather than writing our own code.
- No linter-ignore rules.

## Modal

- Run things on Modal only with user permission.

## Git

- The commit author is the human who runs the session with a `Co-Authored-By` trailer for Claude.

## Writing

- No em dashes.
- American spelling everywhere.
