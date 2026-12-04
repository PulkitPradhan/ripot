# Security policy

## Reporting a vulnerability

Use GitHub’s private vulnerability form when the repository’s Security tab
offers it. If the form is unavailable, ask the maintainer for a private contact
channel using a public issue with no vulnerability details. [Repository advisories](https://github.com/PulkitPradhan/ripot/security/advisories)

Include the affected revision, the component, the expected behavior, and the
observed impact. Use synthetic examples and redact credentials, local paths,
personal information, and private repository content before sharing materials.
Coordinate disclosure timing with the maintainer.

If a credential may have been exposed, revoke or rotate it with the issuer.
Removing a file or closing a pull request leaves existing copies and Git
history intact.

## Data handling

Treat GitHub API responses, local SQLite databases, dataset exports, and model
outputs as potentially sensitive. Keep them out of source control and public
bug reports. The data-source policy describes provenance, retention, and
sharing restrictions. [Data sources](docs/DATA_SOURCES.md)
