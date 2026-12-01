from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("axiom_release_smoke", ROOT / "scripts" / "release_smoke.py")
assert SPEC and SPEC.loader
release_smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_smoke)


def test_roadmap_audit_accepts_all_unique_deliverables() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 141)
    )
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_accepts_implemented_status_with_code_scan_review_pending() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · Implemented; tests passing; code-scan review pending] CodeQL review remains an owner action."
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_accepts_validation_and_registry_publication_pending_status() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · In progress; validation and registry publication pending] SDK packages are not yet published."
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_accepts_registry_publication_pending_status() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · In progress; registry publication pending] Stable SDK packages are implemented but not published."
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_accepts_implemented_sdk_with_publication_gated() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · Implemented; publication gated] SDK code and CI are complete; owner-controlled registry release remains."
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_detects_duplicates_missing_ids_and_unknown_status() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n- [R001 · Maybe] A\n- [R001 · Planned] Duplicate\n"
    issues = release_smoke.roadmap_issues(markdown)
    assert any("Expected 140" in item for item in issues)
    assert any("Missing roadmap IDs" in item for item in issues)
    assert any("Duplicate roadmap IDs: R001" in item for item in issues)
    assert any("Unknown roadmap statuses: Maybe" in item for item in issues)



def test_roadmap_audit_accepts_a_190_item_declared_scope() -> None:
    markdown = "## Product roadmap — 190 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · Planned] Requirement {i}."
        for i in range(1, 191)
    )
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_detects_out_of_range_ids() -> None:
    markdown = (
        "## Product roadmap — 1 scoped deliverable\n"
        "- [R001 · Planned] Valid item\n"
        "- [R1000 · Planned] Out-of-range item\n"
    )
    issues = release_smoke.roadmap_issues(markdown)
    assert any("Unexpected roadmap IDs: R1000" in issue for issue in issues)


def test_roadmap_ui_contract_uses_the_api_declared_scope() -> None:
    client = (
        "expected_items: number; "
        'roadmapAudit: () => requestJson<RoadmapAudit>("/api/diagnostics/roadmap")'
    )
    app = (
        "report.total} / report.integrity.expected_items; "
        "report.counts.implemented === report.integrity.expected_items; "
        'title: "Product roadmap"'
    )
    assert release_smoke.roadmap_ui_issues(app, client) == []

    fixed_count = app.replace("report.total} / report.integrity.expected_items", "report.total} / 190")
    failures = release_smoke.roadmap_ui_issues(fixed_count, client)
    assert any("fixed scope denominator" in issue for issue in failures)

    fixed_milestone = app.replace(
        "report.counts.implemented === report.integrity.expected_items",
        "report.counts.implemented === 120",
    )
    failures = release_smoke.roadmap_ui_issues(fixed_milestone, client)
    assert any("fixed milestone" in issue for issue in failures)

def test_software_update_contract_covers_installation_detection_and_confirmation() -> None:
    app = '''
    | "updates"
    { id: "updates", label: "Software updates" }
    updates: { label: "Software updates" }
    case "updates": return <SoftwareUpdatesPage />;
    function SoftwareUpdatesPage() {
      axiomApi.softwareUpdateStatus
      axiomApi.applySoftwareUpdate
      aria-label="AXIOM update channel"
      MANUAL SOURCE UPDATE
      MANUAL PACKAGE UPDATE
    }
    '''
    client = """
    export type SoftwareUpdateStatus
    export type SoftwareUpdateInstallation
    softwareUpdateStatus:
    applySoftwareUpdate:
    linux_singlefile linux_appimage linux_deb windows_msi macos_binary
    10 * 60_000
    """
    api = """
    @router.get("/update")
    @router.post("/update")
    Explicit update confirmation is required.
    release_channel=status["channel"]
    """
    updater = """
    def detect_installation(
    def get_update_status(
    def download_and_install_for_installation(
    def _install_linux_bundle(
    def _install_linux_singlefile(
    def _install_appimage(
    def _install_macos_binary(
    def _install_windows_executable(
    def _install_source_venv(
    linux_deb windows_msi
    def _release_asset_bytes(
    source_checkout
    """
    cli = '@app.command("update") --check --auto download_and_install_for_installation'
    bash = 'write_install_marker linux_onedir python_venv_source source_checkout release_channel prerelease SOURCE_REF="${SOURCE_REF_OVERRIDE:-$TAG}"'
    windows = 'ValidateSet("beta", "stable") channel = "windows_exe" release_channel = $Channel'
    linux_release = 'write_install_marker "linux_onedir" write_install_marker "linux_singlefile" channel":"linux_deb" DEBIAN/postinst'
    release_workflow = 'channel":"macos_binary" axiom.sha256 channel = "windows_msi" release_channel = $releaseChannel AXIOMInstallMetadata'
    e2e = """
    Software Updates detects the install source
    Install v0.4.0-beta.1
    MANUAL SOURCE UPDATE
    """
    tests = """
    test_update_status_uses_installation_default
    test_update_apply_requires_strict_explicit_confirmation
    test_update_cli_check_uses_detected_channel
    test_update_cli_refuses_automatic_source_checkout_mutation
    test_appimage_detection_uses_the_launched_image
    test_linux_singlefile_update_switches_release_directory
    test_macos_binary_update_verifies_tar
    test_deb_marker_is_detected_as_package_managed
    """
    docs = "axiom update --check axiom update --auto source checkout SHA-256 Linux AppImage macOS standalone .deb Windows MSI"

    args = (app, client, api, updater, cli, bash, windows, e2e, tests, docs, linux_release, release_workflow)
    assert release_smoke.software_update_issues(*args) == []

    missing_confirmation = api.replace("Explicit update confirmation is required.", "")
    failures = release_smoke.software_update_issues(
        app, client, missing_confirmation, updater, cli, bash, windows, e2e, tests, docs, linux_release, release_workflow,
    )
    assert any("Explicit update confirmation is required." in item for item in failures)

    missing_installer_marker = bash.replace("write_install_marker", "write_metadata")
    failures = release_smoke.software_update_issues(
        app, client, api, updater, cli, missing_installer_marker, windows, e2e, tests, docs, linux_release, release_workflow,
    )
    assert any("Bash installer" in item and "write_install_marker" in item for item in failures)


def test_roadmap_audit_requires_a_scope_declaration() -> None:
    markdown = "\n".join(
        f"- [R{i:03d} · Planned] Requirement {i}."
        for i in range(1, 141)
    )
    assert any("exactly one roadmap declaration" in issue for issue in release_smoke.roadmap_issues(markdown))


def test_resource_monitoring_contract_requires_opt_in_bounds_export_and_gui_history() -> None:
    cli = (ROOT / "axiom" / "cli" / "engine.py").read_text(encoding="utf-8")
    panel = (ROOT / "src" / "components" / "EngineTelemetryMonitor.tsx").read_text(encoding="utf-8")
    app = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e" / "telemetry-monitor.spec.ts").read_text(encoding="utf-8")
    core = (ROOT / "axiom" / "core" / "resource_telemetry.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    core_tests = (ROOT / "tests" / "test_resource_telemetry.py").read_text(encoding="utf-8")
    api_tests = (ROOT / "tests" / "test_resource_telemetry_api.py").read_text(encoding="utf-8")

    arguments = (cli, panel, app, e2e, core, api, client, core_tests, api_tests)
    assert release_smoke.resource_monitoring_issues(*arguments) == []
    issues = release_smoke.resource_monitoring_issues(
        cli, panel, app, e2e.replace('name: "Start monitoring"', 'name: "Begin monitoring"'),
        core, api, client, core_tests, api_tests,
    )
    assert any("Browser acceptance" in issue and "Start monitoring" in issue for issue in issues)


def test_gui_page_registration_requires_union_nav_metadata_and_switch() -> None:
    complete = '''
  | "api-playground"
  { id: "api-playground", label: "API Playground" }
  "api-playground": { label: "API Playground" }
  case "api-playground": return <ApiPlayground />;
'''
    assert release_smoke.page_registration_issues(complete, "api-playground") == []
    incomplete = '''
  | "api-playground"
  { id: "api-playground" }
'''
    issues = release_smoke.page_registration_issues(incomplete, "api-playground")
    assert any("page metadata" in item for item in issues)
    assert any("render switch" in item for item in issues)


def test_agent_profile_page_registration_requires_all_four_gui_links() -> None:
    source = '''
  | "agent-profiles"
    id: "agent-profiles"
  "agent-profiles": { label: "Agent Profiles" }
    case "agent-profiles": return <AgentProfiles />;
'''
    assert release_smoke.page_registration_issues(source, "agent-profiles") == []


def test_module_explorer_requires_new_gui_pages_in_the_catalog() -> None:
    complete = 'function ModulesPage() { const entries = [{ id: "api-playground" }, { id: "agent-profiles" }]; }'
    assert release_smoke.module_catalog_issues(complete) == []
    incomplete = "function ModulesPage() { const entries = [{ id: \"api-playground\" }]; }"
    assert any("agent-profiles" in issue for issue in release_smoke.module_catalog_issues(incomplete))


def test_model_registry_filters_are_wired_across_api_client_gui_and_e2e() -> None:
    api_source = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "model-registry-filters.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.model_registry_filter_issues(api_source, client_source, app_source, e2e_source) == []


def test_model_registry_smoke_detects_disconnected_filter_controls() -> None:
    api_source = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "model-registry-filters.spec.ts").read_text(encoding="utf-8")
    broken_app = app_source.replace('aria-label="Exact model tag"', 'aria-label="Removed filter"', 1)
    issues = release_smoke.model_registry_filter_issues(api_source, client_source, broken_app, e2e_source)
    assert any("Exact model tag" in issue for issue in issues)


def test_model_provenance_is_bounded_and_wired_across_cli_api_and_gui() -> None:
    core = (ROOT / "axiom" / "models" / "provenance.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom" / "cli" / "main.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    tests = (ROOT / "tests" / "test_model_provenance.py").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e" / "model-provenance.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "Model-Provenance.md").read_text(encoding="utf-8")
    assert release_smoke.model_provenance_issues(core, api, cli, client, app, tests, e2e, docs) == []


def test_model_provenance_smoke_detects_missing_aggregate_license_limit() -> None:
    core = (ROOT / "axiom" / "models" / "provenance.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom" / "cli" / "main.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    tests = (ROOT / "tests" / "test_model_provenance.py").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e" / "model-provenance.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "Model-Provenance.md").read_text(encoding="utf-8")
    broken = core.replace("MAX_TOTAL_LICENSE_EVIDENCE_BYTES = 16 * 1024**2", "MAX_TOTAL_LICENSE_EVIDENCE_BYTES = 1024**4", 1)
    issues = release_smoke.model_provenance_issues(broken, api, cli, client, app, tests, e2e, docs)
    assert any("MAX_TOTAL_LICENSE_EVIDENCE_BYTES" in issue for issue in issues)


def test_model_provenance_release_contract_covers_path_binding_and_aggregate_limits() -> None:
    core = (ROOT / "axiom" / "models" / "provenance.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom" / "cli" / "main.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    tests = (ROOT / "tests" / "test_model_provenance.py").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e" / "model-provenance.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "Model-Provenance.md").read_text(encoding="utf-8")
    assert release_smoke.model_provenance_issues(core, api, cli, client, app, tests, e2e, docs) == []


def test_request_admission_is_wired_across_core_api_cli_and_runtime_ui() -> None:
    core = (ROOT / "axiom" / "core" / "request_admission.py").read_text(encoding="utf-8")
    engine_core = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    serving_core = (ROOT / "axiom" / "core" / "serving_profiles.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom" / "cli" / "engine.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom" / "api" / "server.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel = (ROOT / "src" / "components" / "EngineServingProfilesPanel.tsx").read_text(encoding="utf-8")
    admission_tests = (
        (ROOT / "tests" / "test_request_admission.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_native_engine.py").read_text(encoding="utf-8")
    )
    serving_tests = (
        (ROOT / "tests" / "test_serving_profiles.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_api_admission_errors.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_axiom_engine_api.py").read_text(encoding="utf-8")
    )
    e2e = (ROOT / "e2e" / "serving-profiles.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "Local-Serving-Profiles.md").read_text(encoding="utf-8")
    assert release_smoke.request_admission_issues(
        core, engine_core, api, serving_core, cli, server, client, panel,
        admission_tests, serving_tests, e2e, docs,
    ) == []


def test_request_admission_release_contract_detects_missing_global_backpressure() -> None:
    core = (ROOT / "axiom" / "core" / "request_admission.py").read_text(encoding="utf-8")
    engine_core = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    serving_core = (ROOT / "axiom" / "core" / "serving_profiles.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom" / "cli" / "engine.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom" / "api" / "server.py").read_text(encoding="utf-8")
    client = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel = (ROOT / "src" / "components" / "EngineServingProfilesPanel.tsx").read_text(encoding="utf-8")
    admission_tests = (
        (ROOT / "tests" / "test_request_admission.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_native_engine.py").read_text(encoding="utf-8")
    )
    serving_tests = (
        (ROOT / "tests" / "test_serving_profiles.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_api_admission_errors.py").read_text(encoding="utf-8")
        + (ROOT / "tests" / "test_axiom_engine_api.py").read_text(encoding="utf-8")
    )
    e2e = (ROOT / "e2e" / "serving-profiles.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs" / "Local-Serving-Profiles.md").read_text(encoding="utf-8")
    broken = core.replace("len(self._waiters) >= self._max_queue", "len(self._waiters) >= 10", 1)
    issues = release_smoke.request_admission_issues(
        broken, engine_core, api, serving_core, cli, server, client, panel,
        admission_tests, serving_tests, e2e, docs,
    )
    assert any("len(self._waiters) >= self._max_queue" in issue for issue in issues)


def test_model_compatibility_report_is_wired_into_the_existing_models_page() -> None:
    core_source = (ROOT / "axiom" / "models" / "compatibility.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "model-registry-filters.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.model_compatibility_issues(core_source, api_source, client_source, app_source, e2e_source) == []


def test_model_compatibility_smoke_detects_missing_gui_action() -> None:
    core_source = (ROOT / "axiom" / "models" / "compatibility.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "workspace.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "model-registry-filters.spec.ts").read_text(encoding="utf-8")
    broken_app = app_source.replace("Check hardware fit for", "Removed fit action", 1)
    issues = release_smoke.model_compatibility_issues(core_source, api_source, client_source, broken_app, e2e_source)
    assert any("compatibility action" in issue for issue in issues)


def test_inference_benchmark_is_wired_from_runtime_gui_to_loopback_engine() -> None:
    core_source = (ROOT / "axiom" / "core" / "inference.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalInferencePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "inference-benchmark.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.inference_benchmark_issues(core_source, api_source, client_source, panel_source, e2e_source) == []


def test_inference_benchmark_smoke_detects_unbounded_or_disconnected_gui() -> None:
    core_source = (ROOT / "axiom" / "core" / "inference.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalInferencePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "inference-benchmark.spec.ts").read_text(encoding="utf-8")
    broken_panel = panel_source.replace("Benchmark this prompt", "Disconnected button", 1)
    issues = release_smoke.inference_benchmark_issues(core_source, api_source, client_source, broken_panel, e2e_source)
    assert any("Benchmark this prompt" in issue for issue in issues)


def test_inference_benchmark_checks_core_api_client_gui_and_browser_tests() -> None:
    core_source = (ROOT / "axiom" / "core" / "inference.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalInferencePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "inference-benchmark.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.inference_benchmark_issues(core_source, api_source, client_source, panel_source, e2e_source) == []


def test_inference_benchmark_smoke_detects_disconnected_button() -> None:
    core_source = (ROOT / "axiom" / "core" / "inference.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalInferencePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "inference-benchmark.spec.ts").read_text(encoding="utf-8")
    broken_panel = panel_source.replace("Benchmark this prompt", "Disconnected button", 1)
    issues = release_smoke.inference_benchmark_issues(core_source, api_source, client_source, broken_panel, e2e_source)
    assert any("Benchmark this prompt" in issue for issue in issues)


def test_runtime_trace_history_is_wired_across_api_client_gui_and_browser_tests() -> None:
    trace_core = (ROOT / "axiom" / "core" / "runtime_traces.py").read_text(encoding="utf-8")
    inference_api = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    diagnostics_api = (ROOT / "axiom" / "api" / "diagnostics.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "RuntimeTracePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "runtime-traces.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.runtime_trace_issues(trace_core, inference_api, diagnostics_api, client_source, app_source, panel_source, e2e_source) == []


def test_runtime_trace_smoke_detects_missing_clear_route() -> None:
    trace_core = (ROOT / "axiom" / "core" / "runtime_traces.py").read_text(encoding="utf-8")
    inference_api = (ROOT / "axiom" / "api" / "inference.py").read_text(encoding="utf-8")
    diagnostics_api = (ROOT / "axiom" / "api" / "diagnostics.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    app_source = (ROOT / "src" / "App.tsx").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "RuntimeTracePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "runtime-traces.spec.ts").read_text(encoding="utf-8")
    broken_api = diagnostics_api.replace('@router.delete("/runtime-traces")', '@router.post("/runtime-traces-clear")', 1)
    issues = release_smoke.runtime_trace_issues(trace_core, inference_api, broken_api, client_source, app_source, panel_source, e2e_source)
    assert any("Runtime trace history API is missing" in issue for issue in issues)


def test_engine_trusted_roots_and_native_execution_are_integrated_end_to_end() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.engine_security_and_lifecycle_issues(engine_source, native_source, api_source, client_source, panel_source, e2e_source) == []


def test_engine_smoke_detects_path_and_native_execution_regressions() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")
    broken_engine = engine_source.replace("trusted-root escapes are not allowed", "unrestricted symlink target", 1)
    issues = release_smoke.engine_security_and_lifecycle_issues(broken_engine, native_source, api_source, client_source, panel_source, e2e_source)
    assert any("trusted-root escapes are not allowed" in issue for issue in issues)


def test_engine_smoke_requires_platform_normalized_trusted_root_containment() -> None:
    engine_source = (ROOT / "axiom/core/engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom/core/native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom/api/engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src/components/LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e/axiom-engine.spec.ts").read_text(encoding="utf-8")
    broken_engine = engine_source.replace(
        "os.path.commonpath((normalized_path, normalized_root)) == normalized_root",
        "normalized_path.startswith(normalized_root)",
        1,
    )
    issues = release_smoke.engine_security_and_lifecycle_issues(
        broken_engine, native_source, api_source, client_source, panel_source, e2e_source,
    )
    assert any("os.path.commonpath((normalized_path, normalized_root)) == normalized_root" in item for item in issues)

    broken_reparse_guard = engine_source.replace(
        "_entry_is_link_or_reparse_point(selected)",
        "selected.is_symlink()",
        1,
    )
    issues = release_smoke.engine_security_and_lifecycle_issues(
        broken_reparse_guard, native_source, api_source, client_source, panel_source, e2e_source,
    )
    assert any("_entry_is_link_or_reparse_point(selected)" in item for item in issues)

    broken_no_follow_metadata = engine_source.replace(
        "entry.stat(follow_symlinks=False)",
        "entry.stat()",
        1,
    )
    issues = release_smoke.engine_security_and_lifecycle_issues(
        broken_no_follow_metadata, native_source, api_source, client_source, panel_source, e2e_source,
    )
    assert any("entry.stat(follow_symlinks=False)" in item for item in issues)

    broken_component_walk = engine_source.replace(
        "with os.scandir(current) as entries:",
        "with os.scandir(root) as entries:",
        1,
    )
    issues = release_smoke.engine_security_and_lifecycle_issues(
        broken_component_walk, native_source, api_source, client_source, panel_source, e2e_source,
    )
    assert any("with os.scandir(current) as entries:" in item for item in issues)


def test_native_engine_smoke_rejects_missing_kv_cache_mechanics() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")
    broken_native = native_source.replace("past_key_values", "discarded_cache")
    issues = release_smoke.engine_security_and_lifecycle_issues(engine_source, broken_native, api_source, client_source, panel_source, e2e_source)
    assert any("past_key_values" in issue for issue in issues)


def test_native_stream_smoke_requires_cooperative_cancel_wiring() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")
    broken_engine = engine_source.replace("cancel_event=cancel_event", "cancel_event=None").replace("cancel_event=cancel_event", "cancel_event=None")
    issues = release_smoke.engine_security_and_lifecycle_issues(
        broken_engine, native_source, api_source, client_source, panel_source, e2e_source
    )
    assert any("cancel_event=cancel_event" in issue for issue in issues)


def test_adapter_preflight_is_wired_across_engine_api_client_gui_and_e2e() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.engine_security_and_lifecycle_issues(
        engine_source, native_source, api_source, client_source, panel_source, e2e_source
    ) == []


def test_native_stop_sequences_are_integrated_and_regression_gated() -> None:
    engine_source = (ROOT / "axiom" / "core" / "engine.py").read_text(encoding="utf-8")
    native_source = (ROOT / "axiom" / "core" / "native_engine.py").read_text(encoding="utf-8")
    api_source = (ROOT / "axiom" / "api" / "engine.py").read_text(encoding="utf-8")
    client_source = (ROOT / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    panel_source = (ROOT / "src" / "components" / "LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    e2e_source = (ROOT / "e2e" / "axiom-engine.spec.ts").read_text(encoding="utf-8")

    assert release_smoke.engine_security_and_lifecycle_issues(
        engine_source, native_source, api_source, client_source, panel_source, e2e_source
    ) == []

    broken_panel = panel_source.replace("stop_sequences: stopSequences,", "stop_sequence: stopSequences,").replace("stop_sequences: stopSequences,", "stop_sequence: stopSequences,")
    issues = release_smoke.engine_security_and_lifecycle_issues(
        engine_source, native_source, api_source, client_source, broken_panel, e2e_source
    )
    assert any("stop_sequences: stopSequences" in issue for issue in issues)


def test_api_playground_smoke_checks_typed_get_only_contract() -> None:
    component = (
        "playgroundRead allowlist GET only Arbitrary URLs mutating methods"
    )
    client = (
        "PlaygroundEndpoint playgroundEndpointPaths playgroundRead method: \"GET\""
    )
    assert release_smoke.api_playground_issues(component, client) == []


def test_api_playground_smoke_rejects_unbounded_client_or_missing_disclosure() -> None:
    component = "playgroundRead allowlist"
    client = "playgroundRead fetch(any_url)"
    issues = release_smoke.api_playground_issues(component, client)
    assert any("typed endpoint allowlist" in issue for issue in issues)
    assert any("disclose the allowlist" in issue for issue in issues)



def test_generated_typed_api_examples_are_wired_from_openapi_to_cli_gui_and_docs() -> None:
    core = (ROOT / "axiom/core/api_examples.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/examples.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom/api/server.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom/cli/api.py").read_text(encoding="utf-8")
    cli_main = (ROOT / "axiom/cli/main.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    component = (ROOT / "src/components/ApiPlayground.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/api-playground.spec.ts").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_api_examples.py").read_text(encoding="utf-8")
    docs = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    assert release_smoke.api_contract_examples_issues(
        core, api, server, cli, cli_main, client, component, e2e, tests, docs,
    ) == []


def test_generated_api_example_smoke_detects_missing_secret_redaction_or_gui_binding() -> None:
    core = (ROOT / "axiom/core/api_examples.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/examples.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom/api/server.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom/cli/api.py").read_text(encoding="utf-8")
    cli_main = (ROOT / "axiom/cli/main.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    component = (ROOT / "src/components/ApiPlayground.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/api-playground.spec.ts").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_api_examples.py").read_text(encoding="utf-8")
    docs = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    broken_core = core.replace("x-axiom-redacted", "x-no-redaction")
    issues = release_smoke.api_contract_examples_issues(
        broken_core, api, server, cli, cli_main, client, component, e2e, tests, docs,
    )
    assert any("x-axiom-redacted" in issue for issue in issues)



def test_hardware_snapshot_release_smoke_requires_opt_in_api_cli_and_gui_contract() -> None:
    core = (ROOT / "axiom/core/hardware_snapshots.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/hardware_snapshots.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom/api/server.py").read_text(encoding="utf-8")
    cli_main = (ROOT / "axiom/cli/main.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    panel = (ROOT / "src/components/HardwareSnapshotPanel.tsx").read_text(encoding="utf-8")
    app = (ROOT / "src/App.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/hardware-snapshots.spec.ts").read_text(encoding="utf-8")
    tests = "\n".join((ROOT / path).read_text(encoding="utf-8") for path in (
        "tests/test_hardware_snapshots.py",
        "tests/test_hardware_snapshots_api.py",
        "tests/test_hardware_snapshots_cli.py",
    ))
    docs = "\n".join((ROOT / path).read_text(encoding="utf-8") for path in (
        "docs/API.md", "docs/wiki/CLI-Reference.md", "docs/Storage-Schemas-and-Migrations.md",
    ))
    assert release_smoke.hardware_snapshot_issues(
        core, api, server, cli_main, client, panel, app, e2e, tests, docs,
    ) == []


def test_hardware_snapshot_release_smoke_detects_missing_opt_in_contract() -> None:
    core = (ROOT / "axiom/core/hardware_snapshots.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/hardware_snapshots.py").read_text(encoding="utf-8")
    server = (ROOT / "axiom/api/server.py").read_text(encoding="utf-8")
    cli_main = (ROOT / "axiom/cli/main.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    panel = (ROOT / "src/components/HardwareSnapshotPanel.tsx").read_text(encoding="utf-8")
    app = (ROOT / "src/App.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/hardware-snapshots.spec.ts").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_hardware_snapshots.py").read_text(encoding="utf-8")
    docs = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    broken_core = core.replace("raise HardwareSnapshotOptInRequired(", "raise MissingOptInGuard(")
    issues = release_smoke.hardware_snapshot_issues(
        broken_core, api, server, cli_main, client, panel, app, e2e, tests, docs,
    )
    assert any("HardwareSnapshotOptInRequired" in item for item in issues)


def test_benchmark_resource_trend_release_contract_is_wired_end_to_end() -> None:
    panel = (ROOT / "src/components/LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    chart = (ROOT / "src/components/BenchmarkResourceTrends.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/axiom-engine.spec.ts").read_text(encoding="utf-8")
    assert release_smoke.benchmark_resource_trend_issues(panel, chart, e2e) == []


def test_benchmark_resource_trend_release_contract_detects_unbounded_or_missing_charts() -> None:
    panel = (ROOT / "src/components/LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    chart = (ROOT / "src/components/BenchmarkResourceTrends.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/axiom-engine.spec.ts").read_text(encoding="utf-8")
    broken_chart = chart.replace("Not reported", "unknown metric")
    failures = release_smoke.benchmark_resource_trend_issues(panel, broken_chart, e2e)
    assert any("Not reported" in issue for issue in failures)


def test_telemetry_export_privacy_release_contract_requires_json_csv_and_clear() -> None:
    monitor = (ROOT / "src/components/EngineTelemetryMonitor.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/telemetry-monitor.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    assert release_smoke.telemetry_export_privacy_issues(monitor, e2e, docs) == []


def test_telemetry_export_privacy_contract_detects_pid_or_missing_csv_controls() -> None:
    monitor = (ROOT / "src/components/EngineTelemetryMonitor.tsx").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/telemetry-monitor.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs/API.md").read_text(encoding="utf-8")
    broken = monitor.replace('anchor.download = "axiom-resource-telemetry.csv"', "anchor.download = 'wrong.csv'")
    failures = release_smoke.telemetry_export_privacy_issues(broken, e2e, docs)
    assert any("axiom-resource-telemetry.csv" in issue for issue in failures)


def test_cross_platform_package_release_contract_requires_wheel_sdist_and_install() -> None:
    verifier = (ROOT / "scripts/verify_package_artifacts.py").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/quality-gates.yml").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_package_artifact_verification.py").read_text(encoding="utf-8")
    docs = (ROOT / "docs/Packaging.md").read_text(encoding="utf-8")
    assert release_smoke.package_verification_issues(verifier, workflow, tests, docs) == []


def test_cross_platform_package_release_contract_detects_missing_sdist_build() -> None:
    verifier = (ROOT / "scripts/verify_package_artifacts.py").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/quality-gates.yml").read_text(encoding="utf-8")
    tests = (ROOT / "tests/test_package_artifact_verification.py").read_text(encoding="utf-8")
    docs = (ROOT / "docs/Packaging.md").read_text(encoding="utf-8")
    broken_workflow = workflow.replace("python -m build --sdist --wheel --outdir dist", "python -m build --wheel --outdir dist")
    failures = release_smoke.package_verification_issues(verifier, broken_workflow, tests, docs)
    assert any("sdist" in issue for issue in failures)


def test_persisted_schema_inventory_release_contract_matches_current_stores() -> None:
    paths = {
        "workflows": "axiom/core/workflows.py",
        "llm_profiles": "axiom/core/llm_profiles.py",
        "security_events": "axiom/core/security_events.py",
        "hardware_snapshots": "axiom/core/hardware_snapshots.py",
        "workspaces": "axiom/core/workspaces.py",
        "prediction_jobs": "axiom/core/prediction_jobs.py",
        "integrations": "axiom/core/integrations.py",
        "permissions": "axiom/core/tool_permissions.py",
        "registry": "axiom/models/registry.py",
        "workspace_metadata": "axiom/core/workspace_metadata.py",
        "fine_tuning": "axiom/core/fine_tuning.py",
        "model_studio": "axiom/core/model_studio.py",
        "runtime_traces": "axiom/core/runtime_traces.py",
        "resource_telemetry": "axiom/core/resource_telemetry.py",
    }
    sources = {name: (ROOT / path).read_text(encoding="utf-8") for name, path in paths.items()}
    docs = (ROOT / "docs/Storage-Schemas-and-Migrations.md").read_text(encoding="utf-8")
    assert release_smoke.persisted_schema_inventory_issues(docs, sources) == []


def test_persisted_schema_inventory_detects_stale_versions_and_missing_store_notes() -> None:
    paths = {
        "workflows": "axiom/core/workflows.py",
        "llm_profiles": "axiom/core/llm_profiles.py",
        "security_events": "axiom/core/security_events.py",
        "hardware_snapshots": "axiom/core/hardware_snapshots.py",
        "workspaces": "axiom/core/workspaces.py",
        "prediction_jobs": "axiom/core/prediction_jobs.py",
        "integrations": "axiom/core/integrations.py",
        "permissions": "axiom/core/tool_permissions.py",
        "registry": "axiom/models/registry.py",
        "workspace_metadata": "axiom/core/workspace_metadata.py",
        "fine_tuning": "axiom/core/fine_tuning.py",
        "model_studio": "axiom/core/model_studio.py",
        "runtime_traces": "axiom/core/runtime_traces.py",
        "resource_telemetry": "axiom/core/resource_telemetry.py",
    }
    sources = {name: (ROOT / path).read_text(encoding="utf-8") for name, path in paths.items()}
    docs = (ROOT / "docs/Storage-Schemas-and-Migrations.md").read_text(encoding="utf-8")
    stale = docs.replace("schema_version: 2", "schema_version: 1", 1).replace(".axiom/tool_permissions.json", ".axiom/missing.json")
    failures = release_smoke.persisted_schema_inventory_issues(stale, sources)
    assert any("schema_version: 2" in failure for failure in failures)
    assert any("tool_permissions.json" in failure for failure in failures)


def test_supply_chain_contract_requires_spdx_and_explicit_dependency_audit() -> None:
    core = (
        'def generate_spdx_sbom(\n"SPDX-2.3"\n"PACKAGE-MANAGER"\n"DEPENDS_ON"\n'
        'MAX_DISTRIBUTIONS = 4096\nMAX_TOTAL_REQUIREMENTS = 50_000\ncontent_sha256=\n'
        'network_access_performed=false\nhost_paths_collected=false\nhost_paths_collected\nnetwork_access_performed\n'
        'def audit_dependency_vulnerabilities(\nallow_network: bool\nexplicit network authorization\n'
        'MAX_AUDIT_OUTPUT_BYTES\n"--local"\n"--format", "json"\nsubprocess.TimeoutExpired\nPIP_INDEX_URL\n"unavailable"'
    )
    api = '@router.get("/sbom")\n@router.post("/dependency-audit")\nallow_network=request.allow_network\ntimeout_seconds=request.timeout_seconds'
    cli = '@security_app.command("sbom")\n@security_app.command("vulnerabilities")\n"--allow-network"\nwrite_report_new('
    client = "SoftwareBillOfMaterials\nDependencyVulnerabilityReport\nsecuritySoftwareBillOfMaterials:\nscanDependencyVulnerabilities:"
    gui = "exportSoftwareBillOfMaterials\nscanDependencyVulnerabilities\nwindow.confirm(\nExport SPDX 2.3 SBOM\nScan dependencies (network)\nunavailable scanner is never described as a clean scan"
    core_tests = (
        "test_spdx_sbom_contains_package_urls_versions_and_installed_dependency_relationships\n"
        "test_spdx_sbom_validates_against_the_official_23_json_schema\n"
        "test_spdx_sbom_bounds_aggregate_requirement_metadata\n"
        "test_spdx_sbom_rejects_unbounded_or_invalid_installed_metadata\n"
        "test_pip_audit_parser_rejects_exit_status_and_finding_mismatches\n"
        "test_report_export_rejects_symlinked_parent_and_existing_symlink\n"
        "test_vulnerability_scan_requires_explicit_network_authorization\n"
        "test_vulnerability_scan_reports_unavailable_scanner_without_claiming_clean\n"
        "test_vulnerability_scan_invokes_scanner_only_after_authorization_and_drops_secret_environment\n"
        "test_vulnerability_scan_does_not_report_clean_on_timeout\n"
        "test_vulnerability_scan_is_single_flight_and_does_not_spawn_concurrent_scanners\n"
        "test_vulnerability_scan_rejects_duplicate_json_object_keys"
    )
    api_tests = (
        "test_security_supply_chain_api_returns_spdx_sbom\n"
        "test_security_supply_chain_api_requires_explicit_network_authorization\n"
        "test_security_supply_chain_api_runs_only_authorized_bounded_dependency_scan\n"
        "test_security_supply_chain_api_rejects_coerced_network_authorization_values"
    )
    e2e = (
        'Export SPDX 2.3 SBOM\nScan dependencies (network)\npage.waitForEvent("dialog")\n'
        'axiom-installed-environment.spdx.json\naxiom-dependency-vulnerability-report.json\nallow_network: true'
    )
    docs = "SPDX 2.3\npip-audit\nnetwork authorization\nunavailable\ninstalled Python\nsecurity-audit\npip-audit>=2.10.1,<3"

    assert release_smoke.supply_chain_issues(core, api, cli, client, gui, core_tests, api_tests, e2e, docs) == []
    failures = release_smoke.supply_chain_issues(
        core.replace("explicit network authorization", ""),
        api, cli, client, gui, core_tests, api_tests, e2e, docs,
    )
    assert any("network authorization" in failure for failure in failures)


def test_dataset_snapshot_release_contract_requires_immutable_store_and_lineage_coverage() -> None:
    from scripts.release_smoke import dataset_snapshot_issues

    core = (
        "class DatasetSnapshotStore\nMAX_SNAPSHOTS = 250\n"
        "MAX_DATASET_BYTES = 1024 * 1024 * 1024\nMAX_TOTAL_SNAPSHOT_BYTES = 10 * 1024 * 1024 * 1024\n"
        "def create_snapshot(\ndef verify(\nfile_lock(\natomic_write_text(\n"
        "record_sha256\nparent_manifest_sha256\nobject_name"
    )
    api = (
        "class WorkspaceDatasetSnapshotInput(BaseModel)\n"
        '@router.get("/dataset-snapshots")\n@router.post("/dataset-snapshots", status_code=201)\n'
        '@router.get("/dataset-snapshots/{snapshot_id}/verify")\n'
        "DatasetSnapshotStore(active_workspace_root())\nopen_regular_file(candidate)"
    )
    cli = (
        '@dataset_app.command("snapshot")\n@dataset_app.command("snapshots")\n'
        '@dataset_app.command("snapshot-verify")\nDatasetSnapshotStore(workspace)\n'
        "find_existing_relative_path(data_root"
    )
    client = (
        "DatasetSnapshotManifest\nDatasetSnapshotHistory\nDatasetSnapshotVerification\n"
        "datasetSnapshots:\ncreateDatasetSnapshot:\nverifyDatasetSnapshot:"
    )
    gui = (
        "snapshotHistory\nsnapshotParentId\nrunSnapshot\nverifySnapshot\n"
        "createDatasetSnapshot(\nverifyDatasetSnapshot(\nParent dataset snapshot\n"
        "Immutable snapshot history\nSnapshot"
    )
    core_tests = (
        "test_snapshot_stores_content_addressed_read_only_object_and_value_free_manifest\n"
        "test_identical_content_is_deduplicated_and_parent_lineage_is_verifiable\n"
        "test_parent_must_be_a_valid_earlier_snapshot_in_the_same_workspace\n"
        "test_snapshot_enforces_source_type_format_and_size_bounds\n"
        "test_snapshot_rejects_tampered_manifest_index_and_hash_chain\n"
        "test_snapshot_verification_detects_modified_object_bytes\n"
        "test_snapshot_rejects_symlinked_workspace_metadata"
    )
    api_tests = (
        "test_dataset_snapshot_api_creates_lists_and_verifies_workspace_snapshots\n"
        "test_dataset_snapshot_api_rejects_unsafe_sources_parent_and_byte_overflow\n"
        "test_dataset_snapshot_api_links_parent_manifest_to_prior_snapshot\n"
        "test_dataset_snapshot_api_returns_not_found_for_unknown_snapshot"
    )
    cli_tests = (
        "test_dataset_snapshot_cli_creates_lists_and_verifies_immutable_history\n"
        "test_dataset_snapshot_cli_rejects_files_outside_workspace_data"
    )
    e2e = (
        "Datasets creates immutable content-addressed snapshots\nParent dataset snapshot\n"
        "Verify\nparent_snapshot_id: firstId\nSnapshot content hash and lineage verified."
    )
    docs = "content-addressed\nhash-chained\nread-only\nparent_snapshot_id\nnot a signed\naxiom dataset snapshot"

    args = (core, api, cli, client, gui, core_tests, api_tests, cli_tests, e2e, docs)
    assert dataset_snapshot_issues(*args) == []
    failures = dataset_snapshot_issues(
        core.replace("file_lock(", ""),
        api, cli, client, gui, core_tests, api_tests, cli_tests, e2e, docs,
    )
    assert any("file_lock(" in failure for failure in failures)



def test_release_smoke_initializes_shared_api_client_before_snapshot_contract(monkeypatch, tmp_path) -> None:
    import ast

    source = (ROOT / "scripts/release_smoke.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    inspect_fn = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "inspect")
    assignments = {}
    for node in inspect_fn.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "client":
                    assignments[target.id] = node.lineno
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "snapshot_client":
                    snapshot_line = node.lineno
    assert assignments["client"] < snapshot_line


def test_benchmark_profile_release_contract_checks_all_integration_layers() -> None:
    from scripts.release_smoke import benchmark_profile_issues

    core = (ROOT / "axiom/core/benchmark_profiles.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/engine.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom/cli/engine.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    panel = (ROOT / "src/components/LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    core_tests = (ROOT / "tests/test_benchmark_profiles.py").read_text(encoding="utf-8")
    api_tests = (ROOT / "tests/test_benchmark_profiles_api.py").read_text(encoding="utf-8")
    cli_tests = (ROOT / "tests/test_axiom_engine_cli.py").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/axiom-engine.spec.ts").read_text(encoding="utf-8")
    docs = (ROOT / "docs/Inference-Benchmarking.md").read_text(encoding="utf-8")

    assert benchmark_profile_issues(core, api, cli, client, panel, core_tests, api_tests, cli_tests, e2e, docs) == []
    assert any("prompt_sha256" in issue for issue in benchmark_profile_issues(
        core.replace("prompt_sha256", "prompt_hash"), api, cli, client, panel,
        core_tests, api_tests, cli_tests, e2e, docs,
    ))

def test_prediction_job_restart_resume_release_contract_covers_every_surface() -> None:
    core = (ROOT / "axiom/core/prediction_jobs.py").read_text(encoding="utf-8")
    api = (ROOT / "axiom/api/prediction_jobs.py").read_text(encoding="utf-8")
    cli = (ROOT / "axiom/cli/engine.py").read_text(encoding="utf-8")
    mcp_server = (ROOT / "axiom/mcp/server.py").read_text(encoding="utf-8")
    permissions = (ROOT / "axiom/core/tool_permissions.py").read_text(encoding="utf-8")
    client = (ROOT / "src/api/client.ts").read_text(encoding="utf-8")
    gui = (ROOT / "src/components/LocalAxiomEnginePanel.tsx").read_text(encoding="utf-8")
    core_tests = (ROOT / "tests/test_prediction_job_resume.py").read_text(encoding="utf-8")
    api_tests = (ROOT / "tests/test_prediction_jobs_api.py").read_text(encoding="utf-8")
    cli_tests = (ROOT / "tests/test_prediction_jobs_cli.py").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/prediction-jobs.spec.ts").read_text(encoding="utf-8")
    docs = (
        (ROOT / "docs/Local-Engine.md").read_text(encoding="utf-8")
        + (ROOT / "docs/integrations.md").read_text(encoding="utf-8")
    )
    sdk_python_client = (ROOT / "sdk/python/axiom_sdk/client.py").read_text(encoding="utf-8")
    sdk_python_types = (ROOT / "sdk/python/axiom_sdk/types.py").read_text(encoding="utf-8")
    sdk_python_exports = (ROOT / "sdk/python/axiom_sdk/__init__.py").read_text(encoding="utf-8")
    sdk_typescript_client = (ROOT / "sdk/typescript/src/client.ts").read_text(encoding="utf-8")
    sdk_typescript_types = (ROOT / "sdk/typescript/src/types.ts").read_text(encoding="utf-8")
    sdk_typescript_exports = (ROOT / "sdk/typescript/src/index.ts").read_text(encoding="utf-8")

    args = (
        core, api, cli, mcp_server, permissions, client, gui,
        core_tests, api_tests, cli_tests, core_tests, e2e, docs,
        sdk_python_client, sdk_python_types, sdk_python_exports,
        sdk_typescript_client, sdk_typescript_types, sdk_typescript_exports,
    )
    assert release_smoke.prediction_job_resume_issues(*args) == []

    failures = release_smoke.prediction_job_resume_issues(
        core.replace("def resume_prediction_job(", "def removed_resume_prediction_job(", 1),
        *args[1:],
    )
    assert any("def resume_prediction_job(" in item for item in failures)





def test_quality_gates_require_python_node_and_release_artifact_security_checks():
    import yaml

    workflow = yaml.load(
        (ROOT / ".github/workflows/quality-gates.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    full_steps = workflow["jobs"]["full-validation"]["steps"]
    cross_platform_steps = workflow["jobs"]["cross-platform-smoke"]["steps"]
    full_runs = "\n".join(step.get("run", "") for step in full_steps)
    cross_runs = "\n".join(step.get("run", "") for step in cross_platform_steps)

    assert any(
        step.get("run") == "npm audit --audit-level=high"
        for step in full_steps
    )
    assert "python -m pip_audit --no-deps --requirement" in full_runs
    assert "pip freeze --exclude-editable" in full_runs
    assert "scripts/verify_package_artifacts.py --dist dist --install-wheel --json" in cross_runs
    assert "tests/test_package_artifact_verification.py" in cross_runs
    assert "tests/test_artifact_security.py" in cross_runs
    assert "npm ci" in full_runs



def test_roadmap_audit_accepts_implemented_status_with_physical_hardware_validation_pending() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · Implemented; physical hardware validation pending] Real-device execution remains gated."
    assert release_smoke.roadmap_issues(markdown) == []


def test_roadmap_audit_accepts_implemented_status_with_codeql_disposition_pending() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · Implemented; CodeQL disposition pending] Security analyzer review remains open."
    assert release_smoke.roadmap_issues(markdown) == []

def test_roadmap_audit_accepts_implemented_status_with_current_head_scanner_validation_pending() -> None:
    markdown = "## Product roadmap — 140 scoped deliverables\n" + "\n".join(
        f"- [R{i:03d} · {'Planned' if i % 2 else 'Implemented; tests passing'}] Requirement {i}."
        for i in range(1, 140)
    )
    markdown += "\n- [R140 · Implemented; current-head and controlled scanner validation pending] SBOM verification remains gated."
    assert release_smoke.roadmap_issues(markdown) == []
