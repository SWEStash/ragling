# GPU Cluster Guide: Basalt and Granite

Owner: Henrik Solberg. Version of September 15, 2026, for Murmur 5.0.

We run two clusters. They share one scheduler and one command line, but not their hardware, limits or calendar. Pick with `--cluster basalt` or `--cluster granite`. Without the flag, a job goes to the cluster of your workspace: Granite for `lang`, Basalt for everybody else.

The two halves of this guide have the same sections. Check which half you are reading.

## Basalt (Denver, 64 GPUs)

### Node types

| Node type | Nodes | GPUs per node | Memory per GPU | System memory | Use |
|---|---|---|---|---|---|
| `b-train8` | 6 | 8 | 48 GB | 768 GB | training |
| `b-infer4` | 4 | 4 | 48 GB | 384 GB | serving only |

### Queues

| Queue | Longest run | GPUs per job | Preemptible |
|---|---|---|---|
| `interactive` | 4 h | 1 | no |
| `batch` | 48 h | 16 | yes, by `urgent` |
| `spot` | 24 h | 8 | yes, by anything |

### Quotas

The 48 training GPUs are divided as follows: `forecast` 16, `lang` 16, `fraud` 8, `rai` 4, and a shared pool of 4 that feeds the interactive queue. Unused quota can be borrowed, and borrowed GPUs are the first to be taken back.

### Preemption

A job on Basalt gets 120 seconds between the stop signal and the kill. That is less than the platform default, because the local disks are fast enough and the cluster is small. If your checkpoint takes longer than that to write, use Granite.

### Storage

Scratch is 40 TB in `/scratch`, and files not read for 14 days are deleted. The project volume in `/projects` has 2 TB per workspace and is backed up nightly. Datasets are mounted read-only in `/data`.

### Maintenance

Second Tuesday of the month, 6:00 to 10:00 a.m. Mountain Time. Jobs that cannot finish before the window are held in the queue, not killed. Serving nodes are patched in pairs, so endpoints stay up.

## Granite (Pittsburgh, 128 GPUs)

### Node types

| Node type | Nodes | GPUs per node | Memory per GPU | System memory | Use |
|---|---|---|---|---|---|
| `g-train8` | 12 | 8 | 80 GB | 1,536 GB | training |
| `g-mix4` | 8 | 4 | 80 GB | 512 GB | serving; spot jobs at night |

Only `g-train8` nodes have the fast interconnect. Multi-node jobs on `g-mix4` are refused.

### Queues

| Queue | Longest run | GPUs per job | Preemptible |
|---|---|---|---|
| `interactive` | 2 h | 2 | no |
| `batch` | 96 h | 32 | yes, by `urgent` |
| `large` | 72 h | 64 | no |
| `spot` | 24 h | 16 | yes, by anything |

The `large` queue opens on Fridays at 6:00 p.m. Eastern Time and needs a booking by Wednesday noon. One job at a time.

### Quotas

The 96 training GPUs: `lang` 56, `forecast` 20, `fraud` 8, `rai` 4, shared pool 8. A job in `large` may exceed the quota of its workspace, since the booking stands in for it.

At night, from 10:00 p.m. to 5:00 a.m. Eastern Time, spot jobs may use up to 12 of the 32 GPUs in the `g-mix4` nodes. They are removed if an endpoint needs to scale.

### Preemption

Granite uses the platform default of 300 seconds. Large sharded checkpoints go over the network here, and we measured writes of up to 210 seconds.

### Storage

Scratch is 120 TB in `/scratch`, and files not read for 7 days are deleted. The project volume has 6 TB per workspace, with a nightly backup. Datasets are in `/data`, synchronized from Denver at 1:00 a.m. Eastern Time. A dataset published in Denver in the morning is therefore not on Granite until the next day.

### Maintenance

Third Thursday of the month, 5:00 to 11:00 a.m. Eastern Time. Jobs that are still running at 5:00 are preempted and return to the queue afterward. This is stricter than in Denver, because the cooling loop is shared by all racks.

## Rules for both

- **Priority.** `spot` is the lowest, `standard` the default and `urgent` the highest. Use of `urgent` is reviewed every Friday.
- **Order.** Inside one priority, the workspace that has used the fewest GPU hours in the past 7 days goes first.
- **Budget.** Every workspace has a monthly GPU-hour budget across both clusters. When it is spent, only `spot` jobs are accepted. Ask for an increase before the 20th.
- **Idle jobs.** An interactive session that keeps its GPU below 5 percent use for 45 minutes is closed. We send a message at 30.
- **Containers.** Only images from the internal registry can run. Images older than 180 days are refused.

## Choosing a cluster

Granite is right for anything that needs more than 48 GB per GPU or more than 16 GPUs. Basalt is usually quicker to start: in August a one-node batch job waited a median of 22 minutes there, against 1 hour and 50 minutes on Granite.

Moving a job between clusters means moving its checkpoint. `murmur job move` does it, but the job must have the resume policy `any`, because no node type exists in both places.

For anything strange, write in #gpu-clusters. For a node that is clearly broken, page the infrastructure on-call and do not reboot it yourself.
