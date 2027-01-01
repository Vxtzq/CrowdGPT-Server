# Notes for the changelog

A pull request that changes the server brings a short note in `changes/next/`. After the merge the
version workflow raises `SERVER_VERSION`, moves the note into `CHANGELOG.md` and empties the folder,
so pull requests no longer edit the same two lines and conflict with each other.

Name the file after the pull request and the kind of change, for example `205.fixed.md`. The kinds
are `new`, `changed`, `fixed`, `removed` and `security`. `193-194.new.md` lists two pull requests.
A change without a public number takes a word instead, such as `solo-check.security.md`.

Write one to three plain sentences ending with a full stop, without the pull request number. A
security note says what got safer, never how it could be attacked.

Don't touch `SERVER_VERSION` or `CHANGELOG.md` in a pull request. Tests, CI and documentation
changes need no note and get no version.

`python scripts/release_notes.py check` tells you if a note is not in the right form.
