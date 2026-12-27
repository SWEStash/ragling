# Personal Data in Training Data: Handling Standard

Standard DGS-04, version 3, effective June 2, 2025. Owner: Beatrice Nolan. Reviewed by Priya Raman.

## Principle

Models at Quillmere do not need to know who anybody is. Training data must be free of direct identifiers before it leaves the restricted zone, and indirect ones are reduced as far as the task permits. This standard says how to find them, what to put in their place, and who can make an exception.

It applies to every dataset used for training, validation, or testing, in any language. Demonstration data shown to customers follows it as well.

## Detection

Detection has two stages, always in this order.

1. **Patterns.** Regular expressions with validation: checksums for card numbers, known formats for phone numbers and tracking codes, a list of email domains.
2. **Entity recognition.** A tagger run on the text left over from the first stage, for person names, street addresses, and places of work. Anything with a confidence of 0.40 or higher is treated as a hit. The threshold is low on purpose. Masking a product called "Martin" costs us little.

Structured columns are not exempt. The free-text fields "delivery notes" and "gift message" hold more names and door codes than the message bodies do.

## What replaces what

| Identifier | Treatment | Result |
|---|---|---|
| Person name | placeholder, numbered within the record | `[PERSON_1]` |
| Email address | placeholder | `[EMAIL]` |
| Phone number | placeholder | `[PHONE]` |
| Street address | placeholder, city kept | `[ADDRESS], Denver` |
| Postal code | shortened to the first three digits | `802` |
| Payment card number | whole record dropped | none |
| Account or loyalty number | keyed hash (HMAC-SHA-256) | 64 characters |
| Order or tracking number | placeholder | `[ORDER]` |
| Date of birth | year only | `1984` |
| Door or gate code | placeholder | `[CODE]` |
| IP address | country only | `US` |

Numbering persons within a record keeps the thread of a conversation readable: `[PERSON_1]` is the same person throughout one ticket, and a different person in the next.

The key for the hash is created by Data Governance for each dataset release and is never given to the team using the data. This allows a person's rows to be found for deletion while making it impossible to join two datasets by account.

A record is dropped for a card number because cards in free text usually come with a name and an expiration date nearby, and we do not trust ourselves to catch all three.

## What stays

- Names of companies, carriers, and stores.
- Merchant names in payment data, unless the merchant is a sole trader using a personal name.
- Job titles without a name ("the driver", "your manager").
- Names of public officials in government publications.
- Product names that look like people's names, once they are on the allow list of the dataset.

Driver names are personal data and are masked, even though they are printed on the delivery slip.

## Audit before release

A person who did not build the dataset reads a random sample of 2,000 records in full. Records are sampled evenly over languages and not in proportion to them, or else the French part would hardly be looked at.

- Up to three missed direct identifiers: the release may go ahead after the pattern behind each miss has been fixed and the complete dataset has been run again.
- Four or more: the release is blocked. Detection is improved, and a fresh sample is drawn.
- A missed card number blocks the release, even if it is the only finding.

The result is stated in the datasheet. Rates of false masking are measured on the same sample. Over 5% of the records with a wrongly masked word is reported but does not block.

## Exceptions

Some work needs real identifiers, for instance improving the detector itself. An exception requires:

1. a written purpose that cannot be met with synthetic or masked data,
2. approval from Beatrice Nolan, and also from Priya Raman if more than 1,000 people are concerned,
3. a named list of no more than five readers,
4. an end date no later than 60 days after approval. There are no renewals; you ask again.

Data under an exception stays in the restricted zone and may not be used to train any model that is delivered to a customer. Results computed from it can leave if they contain no text.

Health information, union membership, religion, and anything about children cannot be granted an exception. If you find it, treat the record as if it had a card number in it.

## Finding a leak later

If you see an unmasked identifier in a released dataset, send the dataset, version, and row identifier to #data-governance-urgent, never the text. Governance checks whether it is one row or a pattern. A pattern affecting 100 records or more leads to a corrected release, and all users of the dataset are informed.

## Responsibilities

The team that builds the dataset runs detection and pays for the time it takes. Data Governance keeps the patterns, the tagger, and the allow lists, and trains the auditors. Budget about a week and a half for detection, audit, and one repetition. Teams that plan two days are always late.
