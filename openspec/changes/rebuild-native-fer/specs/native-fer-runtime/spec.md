## Purpose

Define a deterministic Windows-native facial emotion runtime that processes camera frames locally and performs inference on CUDA without browser or server components.

## ADDED Requirements

### Requirement: Native local processing
The application MUST capture, process, and render frames in one local desktop process and MUST NOT start a browser, web server, or network video stream.

#### Scenario: Start the application
- **WHEN** the user starts the installed FER command with a valid camera and model
- **THEN** a native OpenCV window displays annotated camera frames without opening a browser or listening on a network port

### Requirement: CUDA is mandatory
The inference engine MUST select `CUDAExecutionProvider` as its primary ONNX Runtime provider and MUST stop with an actionable error if CUDA cannot be used.

#### Scenario: CUDA provider is unavailable
- **WHEN** ONNX Runtime cannot create a session with CUDA as the primary provider
- **THEN** startup fails before camera processing and does not fall back to CPU

### Requirement: Explicit model contract
The user MUST provide an ONNX model path and an ordered label list whose length matches the model output dimension. The engine MUST derive spatial input dimensions from the model and MUST reject unsupported tensor layouts or channel counts.

#### Scenario: Label count does not match model output
- **WHEN** the configured label count differs from the model output class count
- **THEN** startup fails with the expected and actual counts

### Requirement: Batched face inference
The engine MUST detect faces with OpenCV's packaged frontal-face cascade, transform all detected face regions to the model input contract, and submit one inference batch per processed frame.

#### Scenario: Multiple faces are visible
- **WHEN** two or more faces are detected in one processed frame
- **THEN** their regions are submitted in one model run and each result retains its corresponding bounding box

### Requirement: Tunable frame cadence
The user MUST be able to configure the camera index, requested resolution, requested frame rate, and inference cadence while invalid values are rejected before camera startup.

#### Scenario: Invalid inference cadence
- **WHEN** the user sets the cadence below one frame
- **THEN** argument parsing stops with a usage error

### Requirement: Observable native runtime
The application MUST display smoothed presentation FPS and MUST print the active camera backend and inference provider at startup.

#### Scenario: Runtime starts successfully
- **WHEN** the camera and CUDA session initialize
- **THEN** the console identifies the camera backend and `CUDAExecutionProvider`, and the window shows FPS
