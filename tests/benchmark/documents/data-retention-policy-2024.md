# Data Retention and Access Policy (2024)

Policy DGP-11, version 1. Effective March 1, 2024. Approved by Ines Falk. Owner: Beatrice Nolan, Data Governance.

## 1. Scope

This policy covers data received from customers and anything derived from it that is used to develop models: raw exports, training datasets, labels, and logs of access to them. Employee records, source code, and accounting documents have policies of their own. It binds employees, contractors, and suppliers with access to our systems.

## 2. Data classes

Every dataset belongs to one class. If a dataset mixes classes, the strictest one applies to all of it.

| Class | Content | Retention |
|---|---|---|
| R1 | Raw customer text (tickets, emails, chats) before masking | 24 months from receipt |
| R2 | Masked training datasets | 48 months from release |
| R3 | Payment records | 42 months from the transaction |
| R4 | Sales and inventory series | 84 months from the sale |
| R5 | Labels and annotation records | 60 months from creation |
| R6 | Access logs | 12 months from the event |

Statistics that cannot be traced back to a person or store are not covered and may be kept.

## 3. Superseded datasets

When a new version of a dataset is released, the former version becomes read-only. It is kept for 24 months after the release of its successor, so that older results can be reproduced, and then deleted. The class limit in section 2 still applies if it ends earlier.

## 4. Access

### 4.1 Who approves

- R1: the data owner of the team that received the data.
- R3: the fraud lead.
- R2, R4, and R5: the dataset steward.
- R6: Data Governance only.

Approval is requested in the access portal with a purpose and an end date. The approver answers within five business days. Silence is not approval.

### 4.2 Duration

A grant is valid for up to 180 days and can be renewed any number of times. When someone changes teams, the manager tells Data Governance within ten business days, and existing grants are reviewed.

### 4.3 Conditions

R1 and R3 are used within company systems only. Copies on laptops are forbidden for R1 and R3 and discouraged for the rest. Contractors can receive R2, R4, and R5. For R1 they need a confidentiality agreement naming the project, and the VP of engineering must agree.

## 5. Deletion

### 5.1 At the end of retention

Data past its limit is deleted within 30 days of the expiry date. The steward runs the deletion and records it in the deletion register with the date, the number of files, and the person responsible.

### 5.2 At the end of a contract

When a customer leaves, all of that customer's R1 and R3 data is deleted within 90 days of the contract end. R2 datasets are handled according to the agreement. Most agreements allow existing datasets to remain in use until their next release but do not allow the customer's data to be included again.

### 5.3 On a person's request

If a person asks, through the customer, for their data to be removed, it is deleted from R1 and R3 within 30 days of the day the request reaches us. In R2 datasets, rows are removed at the next release, since masking normally makes it impossible to find them.

### 5.4 Backups

Backups expire by themselves. Deleted data may remain in them for up to 60 more days. Restoring a backup requires repeating any deletion recorded after its date.

## 6. Exceptions

The VP of engineering can grant an exception to a retention limit for up to 12 months, in writing, with the reason. Typical reasons are a legal hold or a customer dispute. Exceptions are listed in an appendix that is reviewed each January. A legal hold has no end date and stops all deletion of the data concerned until the legal adviser lifts it.

## 7. Roles

| Role | Duty |
|---|---|
| Data owner | knows what was received, from whom, and under which agreement |
| Dataset steward | assigns the class, runs deletions, keeps the datasheet |
| Data Governance | keeps the registers, checks compliance twice a year |
| Everyone | uses data only for the approved purpose |

The half-yearly check looks at ten datasets chosen at random and compares the files present with the registers. Results go to the leadership team in the month that follows.

## 8. Violations

Report a suspected violation to Data Governance on the same working day. Nobody is penalized for reporting their own mistake promptly. Deliberate violations, such as copying R3 data to private storage, are a disciplinary matter.

## 9. Review

The policy is reviewed every two years, or earlier if the law or a large customer agreement requires it. Questions about how it applies to a particular case go to #data-governance. An answer given there is guidance and does not replace an exception under section 6.
