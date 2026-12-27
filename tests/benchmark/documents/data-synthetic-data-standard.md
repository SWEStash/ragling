# Synthetic Data Standard

DGS-07, version 2. In force since August 4, 2025. Owners: Priya Raman and Beatrice Nolan.

## Definition

Synthetic data means records, or parts of records, written by a generative model or a simulator and not observed in the real world. Four cases that people ask about:

- Translating a real ticket with a model makes it synthetic.
- Paraphrasing makes it synthetic.
- Masking personal data does not.
- Removing a sentence from a real passage does not, since no text is generated.

## When you may use it

Permitted purposes are filling gaps where real examples are rare, balancing question types, building tests of robustness that are reported apart from the main results, and developing software before the real data has arrived.

You may not use it to replace data that we are not permitted to have, to increase the size of a dataset without a stated gap, or as evidence of a model's quality in front of a customer. A synthetic copy of a customer's data is still that customer's data.

## Maximum shares

The limits below are measured in the training split, as a percentage of records.

| Use | Maximum share of training records | Additional limit |
|---|---|---|
| Question answering and embeddings | 30% | no more than 40% in any one language |
| Ticket classification | 15% | no more than half of the records of any single label |
| Demand forecasting | 5% | only for products with under 90 days of history |
| Payment fraud | 0% | see below |

Validation and test splits contain no synthetic records, whatever the use.

For payment fraud, simulated transactions are forbidden in training. Simulators reproduce the fraud we already know about, and in our trials they taught the model the simulator's habits. Simulated payments are allowed for load tests, in a separate environment.

To go above a limit, ask Priya Raman. She can allow up to ten additional percentage points for one dataset release, for a single stated gap. No one can grant anything for the splits used in evaluation or for payment fraud.

## Marking

A synthetic record must be recognizable forever, by a person and by a query. These fields are mandatory:

| Field | Content |
|---|---|
| `origin` | the fixed value `synthetic` |
| `gen_model` | name and version of the generator |
| `gen_prompt_sha` | SHA-256 of the prompt template |
| `gen_date` | date of generation, UTC |
| `gen_source_id` | identifier of the real record or passage it was based on, or `none` |
| `gen_batch` | batch number, used for review and removal |

The marks travel with the record. A dataset derived from another one copies them. If a record is edited by a person after generation it stays `synthetic`, and the editor is written in `edited_by`. Data without these fields that turns out to be generated is removed from the dataset, without looking at its quality.

## Generating

Use a generator approved for the class of the source data; the list is on the Data Governance page. External services may receive public documents only. The license of the generator must allow its output to be used for training. Several popular ones do not, and "everyone does it" was not accepted when somebody tried.

Never generate from a record that is itself synthetic. One step from reality is the limit, because errors add up quietly.

Prompts must not ask for real names, companies, or addresses. Output is run through the same detection of personal data as real text. Generators do reproduce things they were trained on.

## Review by people

For each batch, a person reads a random 5% of the records, with a minimum of 500 records per batch. A batch smaller than 500 is read in full. The reader marks each record as acceptable or not, judging three points: is it correct, would a customer plausibly write it, and is it different from its source?

If more than 8% of the sample is unacceptable, the complete batch is thrown away. It must not be cleaned by removing the bad ones that were found, since the unread part has just as many. Between 4% and 8%, a second sample of the same size is read, and the two are combined.

In addition, each batch is compared with the real training data. A record too similar to its source, with more than 70% of the 5-word shingles in common, is a copy and is removed automatically.

## Proving that it helps

Every release with synthetic data requires a comparison: the same model trained with and without it, tested on real data only. If the difference is within the noise of three runs, leave the synthetic part out. The less of it we carry, the easier the next audit will be. Keep the comparison with the dataset's documentation.

## Removal

When a generator is found to be faulty or its license changes, all records with that `gen_model` are removed at the next release. Stewards should be able to produce the count of such records within one business day. If they cannot, the marking has not been done properly.

## Record of approvals

Approvals above a limit are kept on the Data Governance page. As of August 2025 there was one, for a set of Spanish questions, and it was granted for five points out of a possible ten.
