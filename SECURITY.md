# Security

Please report vulnerabilities through GitHub's private vulnerability reporting on this repository (Security tab, "Report
a vulnerability"), not in a public issue. In scope: the gRPC service, the metrics reader and the manifests in `deploy/`,
for example a ScaledObject that makes the scaler connect outside its own namespace, or a metrics response that crashes
it. The replay in `sim/` and the test server in `e2e/` are development tools and are out of scope.
