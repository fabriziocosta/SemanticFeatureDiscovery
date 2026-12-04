# Aesop's Fables demo data

**Source:** Aesop, *Three Hundred Aesop’s Fables*, translated by George Fyler Townsend
(1814–1900), [Project Gutenberg eBook #21](https://www.gutenberg.org/ebooks/21).
Project Gutenberg lists this edition as public domain in the United States.

The 313 fables in `aesop-fables.jsonl` were extracted from the
[Project Gutenberg HTML edition](https://www.gutenberg.org/files/21/21-h/21-h.htm).
The HTML snapshot used for extraction has SHA-256
`ee0122e8a11398dec2a4ca5e6e8ddfe55afdcf8335914534002b38b60c521006`.
Only headings with a numbered fable anchor (`chap01`–`chap313`, with `lchap26`
as in the source) and their following paragraph text were taken. HTML entities
were decoded and line wrapping was normalized; paragraph breaks and the original
wording were kept. Front matter, biography, footnotes, indices, and the
Project Gutenberg wrapper are not documents. Stories with repeated titles
remain separate, identified by their source numbers. No labels were invented.
