# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## code style
- Use meaningful, descriptive variable and function names
- MUST follow PEP 8 style guideline
- Keep components loosely coupled and functions reusable
- Keep the codebase minimal but sufficient: don't just add code — remove unnecessary code and features

## workflow
- After completing a set of code changes, always run type checking
- For performance, prefer running individual tests over the whole test suite
- Expose important commands as pixi tasks
- Document important feature/spec changes and additions in @docs/index.html
- Do not commit code before user testing and code review

## commands
- Refer to the "Tasks & quality" section of @docs/index.html
