# Data Retention and Access Policy (2026)

Policy DGP-11, version 2. Effective April 1, 2026. Approved by Ines Falk. Owner: Beatrice Nolan, Data Governance.

## 1. Who and what this covers

All customer data that Quillmere receives for building models, and all that we produce from it, including embeddings and model outputs that reproduce customer text. It applies to employees and suppliers. Employment and finance records are outside it.

## 2. Classes and retention periods

| Class | Content | Retention | Storage |
|---|---|---|---|
| R1 | Raw customer text before masking | 12 months from receipt | restricted zone |
| R2 | Masked training datasets | 36 months from release | standard zone |
| R3 | Payment records | 30 months from the transaction | restricted zone |
| R4 | Sales and inventory series | 60 months from the sale | standard zone |
| R5 | Labels and annotation records | 60 months from creation | standard zone |
| R6 | Access logs | 24 months from the event | audit store |
| R7 | Embeddings and prompts or outputs containing customer text | 6 months from creation | same zone as the source |

A dataset with mixed content takes the class with the shortest period. Embeddings computed from a public document are not R7.

## 3. Old versions of datasets

Once a successor is released, a dataset version is frozen: no new grants, existing readers keep their access until it runs out. The frozen version is deleted 12 months after its successor was released. If a deployed model was trained on it and must be reproducible for longer, the model's owner asks for an exception under section 7. A manifest with checksums, row counts, and the datasheet is kept forever.

## 4. Getting access

Requests go through the access portal, form DG-12. State the purpose, the dataset version, and the end date.

| Class | Approved by | Maximum grant |
|---|---|---|
| R1 | data owner and Beatrice Nolan, both | 30 days |
| R2, R4, R5 | dataset steward | 90 days |
| R3 | fraud lead and Beatrice Nolan, both | 90 days |
| R6 | Beatrice Nolan | 14 days |
| R7 | owner of the source data | 90 days |

Approvers have three business days. A request that nobody answers is closed as refused, and you may submit it again.

Renewals need a fresh purpose; "still working on it" is not one. When someone changes teams, all grants end on the day of the change. Contractors can be given R2, R4, and R5. They cannot be given R1, R3, or R7 under any circumstances.

No class may be copied to a laptop. For R2 and R4, extracts of at most 10,000 rows can be downloaded to managed laptops for debugging and must be removed within seven days.

## 5. Deletion deadlines

- **Retention ended:** within 14 days after the expiry date. Deletion is automatic for R1, R3, and R7. For the other classes the steward confirms it.
- **Contract ended:** R1, R3, and R7 data of that customer within 45 days of the contract's last day. R2 datasets containing the customer's rows are rebuilt without them within 120 days, unless the agreement says they may stay.
- **Request by a person:** within 14 days of the request reaching us, in all classes where the person can be found. Datasets in R2 are searched with the hashed account identifier.
- **Backups:** deleted data disappears from backups after no more than 35 further days.

Every deletion is written to the deletion register, with the ticket number, the class, and a count before and after. A deletion that is not in the register is treated as not done.

## 6. Checks

Data Governance compares the storage inventory with the registers every quarter, for all datasets. A dataset without a class, a steward, or a datasheet is locked after ten business days' notice. Access logs are sampled monthly for queries that return unusually many R1 rows.

## 7. Exceptions

Exceptions to a period or deadline are granted jointly by Priya Raman and Beatrice Nolan, for no more than six months, renewable once. The request explains why the purpose cannot be met with a shorter period or with less data. Cost of retraining alone is not accepted as a reason. Legal holds are ordered by the legal adviser, suspend deletion for the data named in the hold, and are reviewed every 90 days.

Exceptions in force are published on the Data Governance page. In April 2026 there were three.

## 8. If something goes wrong

Tell Data Governance within four hours if you find data that is kept too long, in the wrong zone, or open to the wrong people. Use the #data-governance-urgent channel. Do not delete it yourself, because we first have to record what it was.

A good-faith report has no consequences for the person making it. Using data for a purpose other than the approved one leads to loss of access for at least 90 days.

## 9. Review and contact

Next review: April 2027. Where a customer agreement is stricter than this policy, the agreement wins. Where it is more lenient, this policy does. The stewards keep a list of stricter agreements, and it is worth looking at before planning a project. For questions, use #data-governance.
