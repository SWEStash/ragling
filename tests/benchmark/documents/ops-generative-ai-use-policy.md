# Generative AI use policy

Document GAI-01, version 1.3. In force since August 3, 2026. Applies to all employees and contractors of Quillmere. Owners: Priya Raman and Beatrice Nolan.

## Principles

You may use generative AI in your work, and in most teams you are expected to. You remain the author of what you deliver. "The assistant wrote it" does not explain a bug, a false statement to a customer or a leaked file.

This policy is about how we use such tools ourselves. What our products generate for customers is governed by the release policy.

## Tools

There are three groups:

- **Internal assistant.** Runs on our own hardware. Prompts and answers never leave Quillmere.
- **Approved external tools.** Covered by a contract that forbids training on our inputs. The list is on the data governance page, and each entry has an owner.
- **Everything else,** including personal accounts with an approved vendor. Not allowed for work, not even for text that seems harmless.

To add a tool, write to data governance with the purpose, the data involved and the monthly cost. Expect an answer within 15 business days. A pilot with up to 10 people and public data only can start at once.

## What data may go where

| Data class | Examples | Internal assistant | Approved external tools |
|---|---|---|---|
| Public | published papers, our website, open-source code | yes | yes |
| Internal | design notes, our own code, meeting notes | yes | yes, except model weights and training recipes |
| Confidential | customer contracts, aggregated customer metrics, prices | yes | only with approval of the account owner, per project |
| Restricted | shoppers' names and addresses, payment records, raw support tickets, credentials | no, except in the review workspace | never |

Masking does not change the class by itself. A support ticket with names removed stays restricted until data governance has confirmed the masking method.

The review workspace is a separate instance of the internal assistant, for annotators and incident responders. Access lasts 14 days and is requested through Beatrice Nolan's team.

## Allowed and forbidden uses

You may use generative AI to:

- write and review code, tests and documentation;
- summarize papers, logs and long threads;
- draft messages to customers, if a person reads them before they go out;
- create synthetic examples for tests, marked as synthetic in the dataset record.

You may not use it to:

- rank, assess or select job applicants or colleagues;
- write performance reviews, including "just the first draft";
- label evaluation data that will be used to approve a release, unless people have checked at least 20% of the labels;
- make a legal, medical or safety statement to anybody outside the company;
- imitate a real person's voice or face.

Agents that act on their own, for example by opening pull requests or running queries, need a named human owner. They must use their own service account. They may not merge code, delete data or spend money.

## Disclosure

- **Code.** Commits with more than 30 generated lines carry the trailer `Assisted-by:` with the tool name. Reviewers are not expected to be more lenient or more severe.
- **Customers.** A document that is mostly generated says so on its first page. Edited text, translated text and corrected grammar do not need a note.
- **Papers and talks.** Follow the rules of the venue. If it has none, use ours for customers.
- **Meetings.** Say so before an automatic note taker joins. If one participant objects, turn it off; no reason is needed.

## Logging

Prompts and answers of the internal assistant are kept for 180 days. In the review workspace they are kept for 30 days and then erased, including backups. Logs are used for debugging, abuse investigations and cost reports. Managers cannot read the prompts of their staff. An investigation needs the agreement of both owners of this policy, and the employee is told within five business days unless the law forbids it.

For approved external tools we receive only usage counts per team.

## If something goes wrong

Report it within 24 hours if restricted data reaches a tool where it does not belong, even if you deleted the chat. Write to the data governance duty address or open an incident. Reports made in good faith have no disciplinary consequences. A case that was hidden and found later does.

The first step is always to contact the vendor for deletion. Data governance does this, not you, because the contract names the channel.

## Costs

Each team has a monthly budget for external tools. At 80% the team lead is notified and at 100% access is paused until the next month or until the lead asks for more. The internal assistant is not billed to teams.

## Exceptions and questions

Priya Raman can approve an exception for up to 90 days, in writing. Exceptions for restricted data in external tools do not exist, so please do not ask for one.

If you are unsure about the class of a file, treat it as one class higher and ask. Beatrice Nolan's team answers most questions the same day.
