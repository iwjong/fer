## Purpose

Define the evidence required before the FER source, model, or dataset can be represented as an iwjong public release.

## ADDED Requirements

### Requirement: Independent source release
The public iwjong repository MUST start from a clean repository history and MUST contain independently implemented source and documentation rather than renamed imported files.

#### Scenario: Prepare first public commit
- **WHEN** the implementation is ready for publication
- **THEN** the release tree excludes the imported repository's commits and files and records iwjong as the contributor

### Requirement: Model provenance gate
Model binaries MUST NOT enter public Git or release assets until their owner, training source, label order, input preprocessing, checksum, and redistribution permission are recorded.

#### Scenario: Model provenance is incomplete
- **WHEN** any required model provenance field is unknown
- **THEN** the public release excludes the model and documents how users supply their own compatible model

### Requirement: Dependency attribution
The release MUST identify third-party runtime dependencies and their licenses, and MUST use the OpenCV-installed cascade instead of copying the cascade file into the source tree.

#### Scenario: Package source is reviewed
- **WHEN** the release manifest is inspected
- **THEN** OpenCV and ONNX Runtime are attributed and no copied cascade XML is present

### Requirement: Evidence-based completion
Static checks and a deterministic harness MUST pass, and CUDA plus camera claims MUST be backed by runs on the target Windows machine.

#### Scenario: Hardware validation is unavailable
- **WHEN** only synthetic or CPU checks have run
- **THEN** the release notes mark CUDA or camera validation as pending rather than passed
