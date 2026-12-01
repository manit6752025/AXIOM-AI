import AxiomOptimizer from "./components/AxiomOptimizer";
import AxiomQuantizer from "./components/AxiomQuantizer";
import ApiPlayground from "./components/ApiPlayground";
import HardwareSnapshotPanel from "./components/HardwareSnapshotPanel";
import RuntimeConnectorPanel from "./components/RuntimeConnectorPanel";
import RuntimeTracePanel from "./components/RuntimeTracePanel";
import EngineTelemetryMonitor from "./components/EngineTelemetryMonitor";
import LocalAxiomEnginePanel from "./components/LocalAxiomEnginePanel";
import EngineServingProfilesPanel from "./components/EngineServingProfilesPanel";
import LocalEngineFabricPanel from "./components/LocalEngineFabricPanel";
import LocalInferencePanel from "./components/LocalInferencePanel";
import LLMClientPanel from "./components/LLMClientPanel";
import AgentProfiles from "./components/AgentProfiles";
import PromptStudioPanel from "./components/PromptStudioPanel";
import ModelStudioPanel from "./components/ModelStudioPanel";
import LocalFineTuningPanel from "./components/LocalFineTuningPanel";
import { downloadBlob } from "./utils/browserDownload";
import { clearFrontendErrorRecords, frontendErrorRecords, reportFrontendError, type FrontendErrorRecord } from "./utils/errorReporting";
import {
  clearFrontendErrorReport,
  FRONTEND_ERROR_EVENT,
  getFrontendErrorReport,
  installFrontendErrorHandlers,
  type FrontendErrorEntry,
} from "./diagnostics/frontendErrors";
import {
  AccessibleDialog,
  ConfirmationDialog,
  DataTable,
  EmptyState,
  FormField as Field,
} from "./components/ui/AccessiblePatterns";
import {
  axiomApi,
  getPendingApiRequestCount,
  type DatasetCleaningPreview,
  type DatasetManifest,
  type DatasetSnapshotHistory,
  type DatasetProfile,
  type DatasetQualityResult,
  type HardwareStatus,
  type McpToolPolicy,
  type PluginManifestRegistry,
  type PluginManifestRecord,
  type McpServerInventory,
  type McpServerHandshake,
  type McpSchemaInspection,
  type McpServerTrustUpdate,
  type RuntimeSnapshot,
  type TrainingPlan as TrainingPlanResult,
  type WorkspaceDataset,
  type WorkspaceCatalog,
  type WorkspaceExperiment,
  type ReproduciblePlanSnapshot,
  type SavedPlanDiff,
  type WorkspaceEvaluationRun,
  type EvaluationExperimentComparison,
  type WorkspaceEvent,
  type WorkspaceDiagnostics,
  type SecurityAudit,
  type DependencyVulnerabilityReport,
  type SecurityEventPage,
  type SecurityEventListItem,
  type RoadmapAudit,
  type SoftwareUpdateStatus,
  type WorkspaceModel,
  type WorkspaceModelCompatibility,
  type WorkspaceWorkflow,
  type WorkflowEdge,
  type WorkflowNode,
  type WorkflowNodePortSchema,
  type WorkflowNodeType,
  type WorkflowDryRun,
  type WorkflowTemplate,
  type WorkspaceModelCandidate,
  type WorkspaceModelInspection,
  type WorkspaceModelProvenance,
  type WorkspaceRuntimeMatrix,
  type LocalEmbeddingsReport,
  type LocalRerankingReport,
  type LocalVisionReport,
  type LocalSpeechTranscriptionReport,
  type LocalSpeechSynthesisReport,
  type KnowledgeBaseSummary,
  type KnowledgeDocumentRecord,
  type KnowledgeSearchReport,
} from "./api/client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, FormEvent, ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  CircleGauge,
  Clock3,
  Command,
  Copy,
  Cpu,
  Database,
  FileCode2,
  FileText,
  Fingerprint,
  GitBranch,
  Gauge,
  Hammer,
  HardDrive,
  KeyRound,
  LayoutDashboard,
  LockKeyhole,
  Menu,
  Moon,
  Network,
  PanelLeftClose,
  Pencil,
  Play,
  Plus,
  RadioTower,
  RefreshCcw,
  Search,
  Settings,
  ShieldCheck,
  SlidersHorizontal,
  Star,
  Sun,
  Tag,
  TerminalSquare,
  TimerReset,
  Trash2,
  TriangleAlert,
  Upload,
  Wrench,
  X,
  Zap,
} from "lucide-react";

function equalSecrets(a: string, b: string): boolean {
  const left = new TextEncoder().encode(a);
  const right = new TextEncoder().encode(b);

  if (left.length !== right.length) {
    return false;
  }

  let diff = 0;

  for (let i = 0; i < left.length; i += 1) {
    diff |= left[i] ^ right[i];
  }

  return diff === 0;
}


type Page =
  | "dashboard"
  | "models"
  | "datasets"
  | "training"
  | "workflows"
  | "evaluation"
  | "runtime"
  | "mcp"
  | "diagnostics"
  | "api-playground"
  | "agent-profiles"
  | "prompt-studio"
  | "roadmap"
  | "updates"
  | "modules"
  | "logs"
  | "settings"
  | "optimizer"
  | "quantizer";

type Theme = "dark" | "light";
type LayoutDensity = "comfortable" | "compact";
type AccentColor = "lime" | "blue" | "violet";
type AppPreferences = {
  sessionTimeoutMinutes: number;
  density: LayoutDensity;
  accentColor: AccentColor;
  reduceMotion: boolean;
  lowPowerMode: boolean;
  dashboardRefreshSeconds: number;
};
type Tone = "success" | "warning" | "danger" | "neutral" | "info";

type NavItem = {
  id: Page;
  label: string;
  description: string;
  icon: LucideIcon;
  section?: string;
};

type CommandPaletteItem = {
  id: string;
  label: string;
  description: string;
  icon: LucideIcon;
  page?: Page;
  action?: () => void;
};

type Notice = {
  message: string;
  tone: Tone;
};

type BackendStatus = "checking" | "online" | "offline";

type BackendConnection = {
  status: BackendStatus;
  lastCheckedAt: number | null;
  lastSuccessAt: number | null;
};

const navItems: NavItem[] = [
  {
    id: "optimizer",
    label: "Agent Optimizer",
    description: "Interactive hardware-aware optimization",
    icon: Zap,
    section: "OPTIMIZATION",
  },
  {
    id: "quantizer",
    label: "Quantization Lab",
    description: "Hardware-aware quantization and fit planning",
    icon: SlidersHorizontal,
  },

  {
    id: "dashboard",
    label: "Control center",
    description: "Workspace overview",
    icon: LayoutDashboard,
    section: "WORKSPACE",
  },
  {
    id: "models",
    label: "Models",
    description: "Registry and metadata",
    icon: BrainCircuit,
  },
  {
    id: "datasets",
    label: "Datasets",
    description: "Inspect and validate data",
    icon: Database,
  },
  {
    id: "training",
    label: "Training",
    description: "Hardware-aware plans",
    icon: Hammer,
  },
  {
    id: "workflows",
    label: "Workflows",
    description: "Build and validate training pipelines",
    icon: GitBranch,
  },
  {
    id: "evaluation",
    label: "Evaluation",
    description: "Quality gates and reports",
    icon: CircleGauge,
  },
  {
    id: "runtime",
    label: "Runtime",
    description: "Local serving and requests",
    icon: RadioTower,
    section: "OPERATIONS",
  },
  {
    id: "mcp",
    label: "MCP inspector",
    description: "Tools and resources",
    icon: Network,
  },
  {
    id: "diagnostics",
    label: "Diagnostics",
    description: "Health and configuration",
    icon: Wrench,
  },
  {
    id: "api-playground",
    label: "API Playground",
    description: "Inspect allowlisted GET endpoints",
    icon: Network,
  },
  {
    id: "agent-profiles",
    label: "Agent Profiles",
    description: "Versioned task-intent metadata",
    icon: ShieldCheck,
  },
  {
    id: "prompt-studio",
    label: "Prompt Studio",
    description: "Typed prompt templates and revision history",
    icon: FileCode2,
  },
  {
    id: "roadmap",
    label: "Roadmap",
    description: "Scoped feature status and integrity",
    icon: FileCode2,
  },
  {
    id: "updates",
    label: "Software updates",
    description: "Check and install verified AXIOM releases",
    icon: ArrowDownToLine,
    section: "SYSTEM",
  },
  {
    id: "modules",
    label: "Module Explorer",
    description: "Find GUI surfaces, CLI command families, and API reference",
    icon: Network,
  },
  {
    id: "logs",
    label: "Logs",
    description: "Runtime event stream",
    icon: TerminalSquare,
  },
  {
    id: "settings",
    label: "Settings",
    description: "Workspace and security",
    icon: Settings,
    section: "SYSTEM",
  },
];

const pageMeta: Record<
  Page,
  { label: string; kicker: string; description: string }
> = {
  optimizer: {
    label: "Agent Optimizer",
    kicker: "BETA 8 / MODEL OPTIMIZATION",
    description: "Interactive questionnaire, hardware detection and quantization planning.",
  },
  quantizer: {
    label: "Quantization Lab",
    kicker: "BETA 8 / HARDWARE OPTIMIZATION",
    description: "Choose an agent profile and hardware target to select a model quantization plan.",
  },
  dashboard: {
    label: "Control center",
    kicker: "CONTROL CENTER / LOCAL WORKSPACE",
    description: "A quiet place to see what is ready, what needs attention, and what is still disconnected.",
  },
  models: {
    label: "Models",
    kicker: "MODEL REGISTRY",
    description: "Inspect model metadata and keep local model decisions close to the rest of your stack.",
  },
  datasets: {
    label: "Datasets",
    kicker: "DATA ENGINEERING",
    description: "Validate, clean, and understand the data that feeds your experiments.",
  },
  training: {
    label: "Training",
    kicker: "MODEL OPTIMIZATION",
    description: "Build a hardware-aware plan and launch bounded local LoRA fine-tuning when optional Transformers/PEFT dependencies are installed.",
  },
  workflows: {
    label: "Workflows",
    kicker: "VISUAL PIPELINES",
    description: "Compose and validate a local workflow graph; execution remains disabled until a runner is available.",
  },
  evaluation: {
    label: "Evaluation",
    kicker: "QUALITY GATES",
    description: "Score precomputed outputs, compare local baselines, and review saved plan snapshots.",
  },
  runtime: {
    label: "Runtime",
    kicker: "LOCAL RUNTIME",
    description: "Check the local Ollama service and generate text from models already installed on this machine.",
  },
  mcp: {
    label: "MCP inspector",
    kicker: "MODEL CONTEXT PROTOCOL",
    description: "Grant tools through named profiles; the MCP server denies ungranted tools by default.",
  },
  diagnostics: {
    label: "Diagnostics",
    kicker: "OBSERVABILITY",
    description: "Find configuration drift and local blockers before they become confusing failures.",
  },
  "api-playground": {
    label: "API Playground",
    kicker: "API INSPECTION / READ-ONLY",
    description: "Inspect a fixed list of safe GET endpoints with bounded timeouts and response previews.",
  },
  "agent-profiles": {
    label: "Agent Profiles",
    kicker: "VERSIONED TASK METADATA",
    description: "Create local task profiles while keeping tool permissions and execution scopes separate.",
  },
  "prompt-studio": {
    label: "Prompt Studio",
    kicker: "VERSIONED PROMPT TEMPLATES",
    description: "Create typed, validated workspace prompts, inspect revisions, and preview literal substitution without invoking a model.",
  },
  roadmap: {
    label: "Roadmap",
    kicker: "SOURCE-DECLARED DELIVERY SCOPE",
    description: "Read the source roadmap, inspect unchecked work, and verify its declared scope without guessing status."
  },
  updates: {
    label: "Software updates",
    kicker: "RELEASE MANAGEMENT / INSTALLATION-AWARE",
    description: "Check the release channel that matches this installation and apply verified application updates without replacing workspaces or model data.",
  },
  modules: {
    label: "Module Explorer",
    kicker: "PLATFORM DIRECTORY / GUI · CLI · API",
    description: "A searchable map of AXIOM capabilities, where each one lives, and how to open the available interface.",
  },
  logs: {
    label: "Logs",
    kicker: "EVENT STREAM",
    description: "Trace what the workspace is doing, not just whether it appears to be running.",
  },
  settings: {
    label: "Settings",
    kicker: "SYSTEM / PREFERENCES",
    description: "Tune the local interface and protect the administrator session.",
  },
};

function pageFromLocation(): Page {
  if (typeof window === "undefined") return "dashboard";
  const requested = new URLSearchParams(window.location.search).get("page");
  if (requested === "api-playground") return "api-playground";
  return navItems.some((item) => item.id === requested) ? requested as Page : "dashboard";
}

const platformModules: Array<{
  page: Page;
  title: string;
  description: string;
  state: string;
  tone: Tone;
  icon: LucideIcon;
}> = [
  {
    page: "optimizer",
    title: "Agent Optimizer",
    description: "Questionnaire-driven model sizing, quantization and benchmark planning",
    state: "Beta 8",
    tone: "success",
    icon: Zap,
  },
  {
    page: "models",
    title: "Models",
    description: "Metadata, formats, parameters, quantization",
    state: "CLI surface",
    tone: "neutral",
    icon: BrainCircuit,
  },
  {
    page: "datasets",
    title: "Datasets",
    description: "JSONL inspection, validation, cleaning",
    state: "CLI surface",
    tone: "neutral",
    icon: Database,
  },
  {
    page: "training",
    title: "Training",
    description: "Hardware-aware planning and optional local LoRA fine-tuning",
    state: "Optional LoRA execution",
    tone: "warning",
    icon: Hammer,
  },
  {
    page: "workflows",
    title: "Workflows",
    description: "Saved and validated training-pipeline designs",
    state: "Design only",
    tone: "neutral",
    icon: GitBranch,
  },
  {
    page: "runtime",
    title: "Runtime",
    description: "Local inference and serving foundation",
    state: "Not connected",
    tone: "warning",
    icon: RadioTower,
  },
];

const activityBars = [38, 50, 46, 64, 58, 72, 68, 80, 74, 88, 82, 92, 86, 96, 90, 100];

type StoredAdminRecord = {
  version: 1;
  username: string;
  salt: string;
  iv: string;
  ciphertext: string;
  updatedAt: number;
};

const ADMIN_KEY = "axiom-admin-v2";
const LEGACY_ADMIN_KEY = "axiom-admin";
const SESSION_KEY = "axiom-session";
const REMEMBERED_SESSION_KEY = "axiom-remembered-session";
const REMEMBER_PREFERENCE_KEY = "axiom-remember-me";
const THEME_KEY = "axiom-theme";
const PREFERENCES_KEY = "axiom-preferences-v1";
const LAST_ACTIVITY_KEY = "axiom-last-activity";

const DEFAULT_PREFERENCES: AppPreferences = {
  sessionTimeoutMinutes: 30,
  density: "comfortable",
  accentColor: "lime",
  reduceMotion: false,
  lowPowerMode: false,
  dashboardRefreshSeconds: 10,
};

function readPreferences(): AppPreferences {
  try {
    const raw = localStorage.getItem(PREFERENCES_KEY);
    if (!raw) return { ...DEFAULT_PREFERENCES };
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== "object") return { ...DEFAULT_PREFERENCES };
    const stored = value as Partial<AppPreferences>;
    const timeout = stored.sessionTimeoutMinutes;
    const refresh = stored.dashboardRefreshSeconds;
    const sessionTimeoutMinutes =
      typeof timeout === "number" && Number.isInteger(timeout) && timeout >= 1 && timeout <= 300
        ? timeout : DEFAULT_PREFERENCES.sessionTimeoutMinutes;
    const requestedRefresh =
      typeof refresh === "number" && Number.isInteger(refresh) &&
      (refresh === 0 || (refresh >= 5 && refresh <= 120))
        ? refresh : DEFAULT_PREFERENCES.dashboardRefreshSeconds;
    const lowPowerMode = stored.lowPowerMode === true;
    return {
      sessionTimeoutMinutes,
      density: stored.density === "compact" ? "compact" : "comfortable",
      accentColor: stored.accentColor === "blue" || stored.accentColor === "violet" ? stored.accentColor : "lime",
      reduceMotion: stored.reduceMotion === true,
      lowPowerMode,
      // Low-power and recurring dashboard polling are incompatible; normalize
      // stale/corrupted persisted state safely instead of reviving both.
      dashboardRefreshSeconds: lowPowerMode ? 0 : requestedRefresh,
    };
  } catch {
    return { ...DEFAULT_PREFERENCES };
  }
}

function validatePreferences(preferences: AppPreferences): string | null {
  if (!Number.isInteger(preferences.sessionTimeoutMinutes) ||
      preferences.sessionTimeoutMinutes < 1 || preferences.sessionTimeoutMinutes > 300) {
    return "Session timeout must be a whole number from 1 to 300 minutes.";
  }
  if (!Number.isInteger(preferences.dashboardRefreshSeconds) ||
      !(preferences.dashboardRefreshSeconds === 0 ||
        (preferences.dashboardRefreshSeconds >= 5 && preferences.dashboardRefreshSeconds <= 120))) {
    return "Dashboard refresh must be Off or between 5 and 120 seconds.";
  }
  if (preferences.lowPowerMode && preferences.dashboardRefreshSeconds > 0) {
    return "Low-power mode and recurring dashboard refresh conflict. Turn refresh Off or disable low-power mode.";
  }
  return null;
}

const ADMIN_VERIFIER = "AXIOM-ADMIN-VERIFIER-V1";

function encodeBase64(bytes: Uint8Array): string {
  let binary = "";

  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }

  return btoa(binary);
}

function decodeBase64(value: string): Uint8Array {
  return Uint8Array.from(atob(value), (character) => character.charCodeAt(0));
}

async function derivePasswordKey(password: string, salt: Uint8Array): Promise<CryptoKey> {
  const baseKey = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(password),
    "PBKDF2",
    false,
    ["deriveKey"],
  );

  return crypto.subtle.deriveKey(
    {
      name: "PBKDF2",
      salt: new Uint8Array(salt).buffer as ArrayBuffer,
      iterations: 310000,
      hash: "SHA-256",
    },
    baseKey,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"],
  );
}

async function encryptVerifier(password: string, salt: Uint8Array, iv: Uint8Array): Promise<string> {
  const key = await derivePasswordKey(password, salt);
  const encrypted = await crypto.subtle.encrypt(
    { name: "AES-GCM", iv: new Uint8Array(iv) },
    key,
    new TextEncoder().encode(ADMIN_VERIFIER),
  );

  return encodeBase64(new Uint8Array(encrypted));
}

async function decryptVerifier(password: string, record: StoredAdminRecord): Promise<boolean> {
  try {
    const key = await derivePasswordKey(password, decodeBase64(record.salt));
    const decrypted = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: new Uint8Array(decodeBase64(record.iv)) },
      key,
      decodeBase64(record.ciphertext) as unknown as BufferSource,
    );

    return equalSecrets(new TextDecoder().decode(decrypted), ADMIN_VERIFIER);
  } catch {
    return false;
  }
}

function readAdmin(): StoredAdminRecord | null {
  const raw = localStorage.getItem(ADMIN_KEY);

  if (!raw) {
    localStorage.removeItem(LEGACY_ADMIN_KEY);
    return null;
  }

  try {
    const value: unknown = JSON.parse(raw);

    if (
      !value ||
      typeof value !== "object" ||
      (value as Partial<StoredAdminRecord>).version !== 1 ||
      typeof (value as Partial<StoredAdminRecord>).username !== "string" ||
      typeof (value as Partial<StoredAdminRecord>).salt !== "string" ||
      typeof (value as Partial<StoredAdminRecord>).iv !== "string" ||
      typeof (value as Partial<StoredAdminRecord>).ciphertext !== "string"
    ) {
      return null;
    }

    return value as StoredAdminRecord;
  } catch {
    return null;
  }
}

function getStoredTheme(): Theme {
  return localStorage.getItem(THEME_KEY) === "light" ? "light" : "dark";
}

function isAuthenticated(): boolean {
  if (!readAdmin()) return false;
  const hasSession = sessionStorage.getItem(SESSION_KEY) === "1" ||
    localStorage.getItem(REMEMBERED_SESSION_KEY) === "1";
  if (!hasSession) return false;

  const lastActivityRaw = localStorage.getItem(LAST_ACTIVITY_KEY);
  const lastActivity = Number(lastActivityRaw);
  if (!lastActivityRaw || !Number.isFinite(lastActivity) || lastActivity <= 0) {
    // Preserve sessions created by an older AXIOM version, starting the new
    // configurable idle timer from the first upgraded page load.
    localStorage.setItem(LAST_ACTIVITY_KEY, String(Date.now()));
    return true;
  }
  if (Date.now() - lastActivity >= readPreferences().sessionTimeoutMinutes * 60_000) {
    sessionStorage.removeItem(SESSION_KEY);
    localStorage.removeItem(REMEMBERED_SESSION_KEY);
    localStorage.removeItem(LAST_ACTIVITY_KEY);
    return false;
  }
  return true;
}

function getAdministratorName(): string {
  return readAdmin()?.username ?? "Administrator";
}

async function currentAdministrator(): Promise<string> {
  return getAdministratorName();
}


function getGreeting(): string {
  const hour = new Date().getHours();

  if (hour >= 5 && hour < 12) {
    return "Good morning";
  }

  if (hour >= 12 && hour < 18) {
    return "Good afternoon";
  }

  return "Good evening";
}

async function saveAdministrator(
  username: string,
  password: string,
): Promise<void> {
  const normalizedUsername = username.trim();

  if (normalizedUsername.length < 3 || password.length === 0) {
    throw new Error("Invalid administrator credentials.");
  }

  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ciphertext = await encryptVerifier(password, salt, iv);

  const record: StoredAdminRecord = {
    version: 1,
    username: normalizedUsername,
    salt: encodeBase64(salt),
    iv: encodeBase64(iv),
    ciphertext,
    updatedAt: Date.now(),
  };

  localStorage.setItem(
    ADMIN_KEY,
    JSON.stringify(record),
  );
  localStorage.removeItem(LEGACY_ADMIN_KEY);
}

async function verifyAdministrator(
  username: string,
  password: string,
): Promise<boolean> {
  const admin = readAdmin();

  if (!admin || admin.username !== username.trim()) {
    return false;
  }

  return decryptVerifier(password, admin);
}

function App() {

  const [theme, setTheme] = useState<Theme>(getStoredTheme);
  const [preferences, setPreferences] = useState<AppPreferences>(readPreferences);
  const [booted, setBooted] = useState(
    () => localStorage.getItem("axiom-booted") === "1",
  );
  const [setupDone, setSetupDone] = useState(
    () => localStorage.getItem("axiom-setup") === "1" && Boolean(readAdmin()),
  );
  const [authenticated, setAuthenticated] = useState(isAuthenticated);
  const [page, setPage] = useState<Page>(pageFromLocation);
  const [username, setUsername] = useState("Administrator");

  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [changePasswordOpen, setChangePasswordOpen] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [backendConnection, setBackendConnection] = useState<BackendConnection>({
    status: "checking",
    lastCheckedAt: null,
    lastSuccessAt: null,
  });
  const [pendingApiRequests, setPendingApiRequests] = useState(0);
  const [clockNow, setClockNow] = useState(() => Date.now());

  useEffect(() => installFrontendErrorHandlers(), []);

  useEffect(() => {
    let baseline: string | null = null;
    let checking = false;
    let stopped = false;
    const inspectBuild = async () => {
      if (stopped || checking || document.visibilityState === "hidden") return;
      checking = true;
      try {
        const latest = await axiomApi.uiBuildFingerprint();
        if (stopped) return;
        if (baseline === null) {
          baseline = latest.fingerprint;
        } else if (latest.fingerprint !== baseline) {
          stopped = true;
          // A same-origin reload preserves localStorage and this tab's sessionStorage.
          window.location.reload();
        }
      } catch {
        // Older packaged servers and temporarily restarting APIs simply skip a poll.
      } finally {
        checking = false;
      }
    };
    const interval = window.setInterval(() => void inspectBuild(), 2_000);
    document.addEventListener("visibilitychange", inspectBuild);
    void inspectBuild();
    return () => {
      stopped = true;
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", inspectBuild);
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    document.documentElement.dataset.density = preferences.density;
    document.documentElement.dataset.accent = preferences.accentColor;
    document.documentElement.dataset.reducedMotion = String(preferences.reduceMotion || preferences.lowPowerMode);
  }, [theme, preferences]);

  const checkBackend = useCallback(async () => {
    setBackendConnection((current) => ({
      ...current,
      status: current.status === "online" ? "online" : "checking",
    }));
    try {
      const health = await axiomApi.health();
      const checkedAt = Date.now();
      setBackendConnection((current) => ({
        status: health.status === "ok" ? "online" : "offline",
        lastCheckedAt: checkedAt,
        lastSuccessAt: health.status === "ok" ? checkedAt : current.lastSuccessAt,
      }));
    } catch {
      setBackendConnection((current) => ({
        ...current,
        status: "offline",
        lastCheckedAt: Date.now(),
      }));
    }
  }, []);

  useEffect(() => {
    const onRequestStart = () => setPendingApiRequests((count) => count + 1);
    const onRequestEnd = (event: Event) => {
      setPendingApiRequests((count) => Math.max(0, count - 1));
      const detail = (event as CustomEvent<{ ok?: boolean; at?: number }>).detail;
      if (detail?.ok && typeof detail.at === "number") {
        setBackendConnection((current) => ({ ...current, lastSuccessAt: detail.at ?? current.lastSuccessAt }));
      }
    };
    window.addEventListener("axiom:api-request-start", onRequestStart);
    window.addEventListener("axiom:api-request-end", onRequestEnd);
    // Child page effects can dispatch requests before this parent effect subscribes.
    // Reconcile the snapshot after subscribing so those starts are not lost.
    setPendingApiRequests(getPendingApiRequestCount());
    return () => {
      window.removeEventListener("axiom:api-request-start", onRequestStart);
      window.removeEventListener("axiom:api-request-end", onRequestEnd);
    };
  }, []);

  useEffect(() => {
    if (!authenticated) {
      setBackendConnection({ status: "checking", lastCheckedAt: null, lastSuccessAt: null });
      return;
    }
    void checkBackend();
    const intervalSeconds = preferences.lowPowerMode ? 0 : preferences.dashboardRefreshSeconds;
    const timer = intervalSeconds > 0
      ? window.setInterval(() => void checkBackend(), intervalSeconds * 1000)
      : undefined;
    return () => {
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [authenticated, preferences.lowPowerMode, preferences.dashboardRefreshSeconds, checkBackend]);

  useEffect(() => {
    const timer = window.setInterval(() => setClockNow(Date.now()), 15_000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const restorePage = () => setPage(pageFromLocation());
    window.addEventListener("popstate", restorePage);
    return () => window.removeEventListener("popstate", restorePage);
  }, []);

  useEffect(() => {
    if (!notice) {
      return;
    }

    const timeout = window.setTimeout(() => setNotice(null), 4200);
    return () => window.clearTimeout(timeout);
  }, [notice]);

  useEffect(() => {
    if (!authenticated) return;

    let timeout: number | undefined;
    let lastWrite = 0;
    const removeSession = () => {
      sessionStorage.removeItem(SESSION_KEY);
      localStorage.removeItem(REMEMBERED_SESSION_KEY);
      localStorage.removeItem(LAST_ACTIVITY_KEY);
      setAuthenticated(false);
      setChangePasswordOpen(false);
      setNotice({
        message: `Your session expired after ${preferences.sessionTimeoutMinutes} minutes of inactivity.`,
        tone: "warning",
      });
    };
    const scheduleExpiry = () => {
      if (timeout !== undefined) window.clearTimeout(timeout);
      const stored = Number(localStorage.getItem(LAST_ACTIVITY_KEY));
      const lastActivity = Number.isFinite(stored) && stored > 0 ? stored : Date.now();
      const remaining = preferences.sessionTimeoutMinutes * 60_000 - (Date.now() - lastActivity);
      timeout = window.setTimeout(() => {
        const latest = Number(localStorage.getItem(LAST_ACTIVITY_KEY));
        const effectiveLastActivity = Number.isFinite(latest) && latest > 0 ? latest : lastActivity;
        if (Date.now() - effectiveLastActivity >= preferences.sessionTimeoutMinutes * 60_000) {
          removeSession();
        } else {
          scheduleExpiry();
        }
      }, Math.max(0, remaining));
    };
    const recordActivity = () => {
      const now = Date.now();
      // Write at most once every two seconds; mouse movement must not churn
      // localStorage, but the timeout is recalculated for each event.
      if (now - lastWrite >= 2_000) {
        localStorage.setItem(LAST_ACTIVITY_KEY, String(now));
        lastWrite = now;
      }
      scheduleExpiry();
    };
    const activityEvents = ["mousemove", "mousedown", "keydown", "touchstart", "scroll", "pointerdown", "focus"];
    const onStorage = (event: StorageEvent) => {
      if (event.key === LAST_ACTIVITY_KEY || event.key === PREFERENCES_KEY) scheduleExpiry();
    };
    const onVisibility = () => {
      if (document.visibilityState === "visible") recordActivity();
    };

    activityEvents.forEach((event) => window.addEventListener(event, recordActivity, { passive: true }));
    window.addEventListener("storage", onStorage);
    document.addEventListener("visibilitychange", onVisibility);
    if (!localStorage.getItem(LAST_ACTIVITY_KEY)) {
      localStorage.setItem(LAST_ACTIVITY_KEY, String(Date.now()));
    }
    scheduleExpiry();

    return () => {
      if (timeout !== undefined) window.clearTimeout(timeout);
      activityEvents.forEach((event) => window.removeEventListener(event, recordActivity));
      window.removeEventListener("storage", onStorage);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [authenticated, preferences.sessionTimeoutMinutes]);

  useEffect(() => {
    const onError = (event: ErrorEvent) => reportFrontendError("window", event.error ?? event.message);
    const onUnhandledRejection = (event: PromiseRejectionEvent) => reportFrontendError("promise", event.reason);
    window.addEventListener("error", onError);
    window.addEventListener("unhandledrejection", onUnhandledRejection);
    return () => { window.removeEventListener("error", onError); window.removeEventListener("unhandledrejection", onUnhandledRejection); };
  }, []);

  useEffect(() => {
    if (!authenticated) {
      return;
    }

    currentAdministrator()
      .then(setUsername)
      .catch(() => setUsername("Administrator"));
  }, [authenticated]);

  const setAndPersistTheme = (nextTheme: Theme) => {
    localStorage.setItem(THEME_KEY, nextTheme);
    setTheme(nextTheme);
  };

  const savePreferences = (nextPreferences: AppPreferences): string | null => {
    const validationError = validatePreferences(nextPreferences);
    if (validationError) return validationError;
    try {
      localStorage.setItem(PREFERENCES_KEY, JSON.stringify(nextPreferences));
      setPreferences(nextPreferences);
      return null;
    } catch {
      return "Preferences could not be saved in this browser profile.";
    }
  };

  const notify = (message: string, tone: Tone = "info") => {
    setNotice({ message, tone });
  };

  const backendStale = backendConnection.status === "online"
    && backendConnection.lastSuccessAt !== null
    && clockNow - backendConnection.lastSuccessAt > 60_000;

  const navigate = (nextPage: Page) => {
    if (nextPage !== page) {
      const url = new URL(window.location.href);
      url.searchParams.set("page", nextPage);
      window.history.pushState({ page: nextPage }, "", url);
    }
    setPage(nextPage);
    setMobileNavOpen(false);
  };

  if (!booted) {
    return (
      <Welcome
        theme={theme}
        setTheme={setAndPersistTheme}
        onStart={() => {
          localStorage.setItem("axiom-booted", "1");
          setBooted(true);
        }}
      />
    );
  }

  if (!setupDone) {
    return (
      <Setup
        theme={theme}
        setTheme={setAndPersistTheme}
        onComplete={async (username, password) => {
          await saveAdministrator(username, password);
          localStorage.setItem("axiom-setup", "1");
          setUsername(username.trim());
          sessionStorage.removeItem(SESSION_KEY);
          localStorage.removeItem(REMEMBERED_SESSION_KEY);
          localStorage.removeItem(LAST_ACTIVITY_KEY);

          window.setTimeout(() => {
            setSetupDone(true);
            setAuthenticated(false);
          }, 850);
        }}
      />
    );
  }

  if (!authenticated) {
    return (
      <LoginScreen
        theme={theme}
        setTheme={setAndPersistTheme}
        onLogin={(rememberMe) => {
          sessionStorage.setItem(SESSION_KEY, "1");
          localStorage.setItem(LAST_ACTIVITY_KEY, String(Date.now()));
          localStorage.setItem(REMEMBER_PREFERENCE_KEY, rememberMe ? "1" : "0");
          if (rememberMe) {
            localStorage.setItem(REMEMBERED_SESSION_KEY, "1");
          } else {
            localStorage.removeItem(REMEMBERED_SESSION_KEY);
          }
          setAuthenticated(true);
        }}
      />
    );
  }

  const logout = () => {
    sessionStorage.removeItem(SESSION_KEY);
    localStorage.removeItem(REMEMBERED_SESSION_KEY);
    localStorage.removeItem(LAST_ACTIVITY_KEY);
    setAuthenticated(false);
    setChangePasswordOpen(false);
  };

  return (
    <div className={`app-shell ${theme} ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      <Sidebar
        page={page}
        setPage={navigate}
        mobileOpen={mobileNavOpen}
        closeMobile={() => setMobileNavOpen(false)}
        collapsed={sidebarCollapsed}
        toggleCollapsed={() => setSidebarCollapsed((value) => !value)}
      />
      {mobileNavOpen && (
        <button
          type="button"
          className="mobile-scrim"
          aria-label="Close navigation"
          onClick={() => setMobileNavOpen(false)}
        />
      )}

      <div className="main-shell">
        <Topbar
          theme={theme}
          setTheme={setAndPersistTheme}
          page={page}
          username={username}
          onOpenNavigation={() => setMobileNavOpen(true)}
          onLogout={logout}
          onChangePassword={() => setChangePasswordOpen(true)}
          navigate={navigate}
          backendStatus={backendConnection.status}
          backendStale={backendStale}
          backendLastSuccessAt={backendConnection.lastSuccessAt}
          pendingApiRequests={pendingApiRequests}
          clockNow={clockNow}
          onRetryBackend={() => void checkBackend()}
        />

        <main id="main-content" className="page-wrap" tabIndex={-1}>
          <WorkspacePage
            page={page}
            username={username}
            theme={theme}
            setTheme={setAndPersistTheme}
            preferences={preferences}
            onSavePreferences={savePreferences}
            setPage={navigate}
            onNotify={notify}
            onChangePassword={() => setChangePasswordOpen(true)}
          />
        </main>
      </div>

      {changePasswordOpen && (
        <ChangePasswordDialog
          onClose={() => setChangePasswordOpen(false)}
          onSuccess={() => {
            sessionStorage.removeItem(SESSION_KEY);
            localStorage.removeItem(REMEMBERED_SESSION_KEY);
            localStorage.removeItem(LAST_ACTIVITY_KEY);
            setChangePasswordOpen(false);
            setAuthenticated(false);
            setNotice({ message: "Password changed. Sign in again to continue.", tone: "success" });
          }}
        />
      )}

      {notice && <NoticeToast notice={notice} onDismiss={() => setNotice(null)} />}
    </div>
  );
}

function AxiomMark({ small = false }: { small?: boolean }) {
  return <img className={`axiom-mark ${small ? "small" : ""}`} src="./axiom-mark.svg" alt="" aria-hidden="true" draggable={false} />;
}

function ThemeToggle({ theme, setTheme }: { theme: Theme; setTheme: (theme: Theme) => void }) {
  const nextTheme = theme === "dark" ? "light" : "dark";

  return (
    <button
      type="button"
      className="icon-button"
      aria-label={`Switch to ${nextTheme} theme`}
      title={`Switch to ${nextTheme} theme`}
      onClick={() => setTheme(nextTheme)}
    >
      {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
    </button>
  );
}

function Welcome({
  theme,
  setTheme,
  onStart,
}: {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  onStart: () => void;
}) {
  return (
    <div className={`auth-layout ${theme}`}>
      <div className="auth-topline">
        <BrandLockup />
        <ThemeToggle theme={theme} setTheme={setTheme} />
      </div>

      <div className="welcome-grid">
        <section className="welcome-copy" aria-labelledby="welcome-title">
          <StepRail current={1} />
          <p className="eyebrow">FIRST BOOT / AXIOM CONTROL CENTER</p>
          <h1 id="welcome-title">
            Build AI.
            <br />
            <span>Own AI.</span>
          </h1>
          <p className="lede">
            A local-first workspace for models, datasets, training plans, evaluation,
            and runtime decisions, kept close to the engineers making them.
          </p>
          <div className="welcome-actions">
            <button type="button" className="button primary-button" onClick={onStart}>
              Begin setup <ArrowRight size={17} />
            </button>
            <span className="quiet-note">
              <ShieldCheck size={15} /> Stored locally on this installation
            </span>
          </div>
        </section>

        <section className="preview-frame" aria-label="AXIOM workspace preview">
          <div className="preview-header">
            <div className="window-controls" aria-hidden="true"><i /><i /><i /></div>
            <span>AXIOM / CONTROL CENTER</span>
            <StatusPill tone="success">LOCAL</StatusPill>
          </div>
          <div className="preview-body">
            <div className="preview-sidebar">
              <AxiomMark small />
              <span className="preview-line active" />
              <span className="preview-line" />
              <span className="preview-line" />
              <span className="preview-line short" />
            </div>
            <div className="preview-content">
              <div className="preview-kicker">CONTROL CENTER / LOCAL WORKSPACE</div>
              <div className="preview-title">Everything important, in view.</div>
              <div className="preview-status-row">
                <div><span>Workspace</span><b>Ready for setup</b></div>
                <div><span>Runtime</span><b>Not connected</b></div>
              </div>
              <div className="preview-bars" aria-hidden="true">
                {activityBars.slice(0, 10).map((height, index) => (
                  <i key={index} style={{ height: `${height}%` }} />
                ))}
              </div>
              <div className="preview-footer"><span className="status-dot" /> Local, private, inspectable</div>
            </div>
          </div>
        </section>
      </div>

      <div className="auth-footer">
        <span>AXIOM / 0.3.0-beta.8</span>
        <span>LOCAL · PRIVATE · ENGINEERED FOR AI</span>
      </div>
    </div>
  );
}

function BrandLockup() {
  return (
    <div className="brand-lockup">
      <AxiomMark />
      <div>
        <b>AXIOM</b>
        <span>AI ENGINEERING PLATFORM</span>
      </div>
    </div>
  );
}

function StepRail({ current }: { current: 1 | 2 | 3 }) {
  return (
    <div className="step-rail" aria-label={`Setup step ${current} of 3`}>
      {[1, 2, 3].map((step) => (
        <span key={step} className={step <= current ? "active" : ""}>
          0{step}
        </span>
      ))}
    </div>
  );
}

function Setup({
  theme,
  setTheme,
  onComplete,
}: {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  onComplete: (username: string, password: string) => Promise<void>;
}) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [reveal, setReveal] = useState(false);
  const [created, setCreated] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const passwordChecks = getPasswordChecks(password);
  const usernameValid = username.trim().length >= 3;
  const passwordsMatch = password.length > 0 && password === confirm;
  const passwordValid = Object.values(passwordChecks).every(Boolean);
  const canContinue = usernameValid && passwordValid && passwordsMatch && !saving;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!canContinue) {
      return;
    }

    setSaving(true);
    setError("");

    try {
      await onComplete(username, password);
      setCreated(true);
    } catch {
      setError("Unable to save the local administrator. Try again.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className={`auth-layout centered ${theme}`}>
      <div className="auth-topline">
        <BrandLockup />
        <ThemeToggle theme={theme} setTheme={setTheme} />
      </div>

      <div className="setup-shell">
        {created ? (
          <div className="success-state">
            <div className="success-mark"><Check size={26} /></div>
            <p className="eyebrow">STEP 3 OF 3 / COMPLETE</p>
            <h1>Administrator created.</h1>
      <p className="lede">Your local workspace is ready. Opening secure sign in...</p>
          </div>
        ) : (
          <form className="auth-form panel-surface" onSubmit={submit}>
            <div className="form-topline">
              <StepRail current={2} />
              <StatusPill tone="neutral">LOCAL ONLY</StatusPill>
            </div>
            <p className="eyebrow">STEP 2 OF 3 / ADMINISTRATOR</p>
            <h1>Create your administrator.</h1>
            <p className="form-intro">This account protects access to the AXIOM Control Center on this installation.</p>

            <Field label="Username" htmlFor="setup-username" hint={usernameValid ? "Username is ready" : "Use at least 3 characters"}>
              <input
                id="setup-username"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                placeholder="administrator"
                autoComplete="username"
                spellCheck={false}
                autoFocus
                aria-invalid={username.length > 0 && !usernameValid}
              />
            </Field>

            <Field
              label="Password"
              htmlFor="setup-password"
              hint="Use a password you do not reuse elsewhere."
              action={
                <button
                  type="button"
                  className="field-action"
                  aria-pressed={reveal}
                  onClick={() => setReveal((value) => !value)}
                >
                  {reveal ? "Hide" : "Show"}
                </button>
              }
            >
              <input
                id="setup-password"
                type={reveal ? "text" : "password"}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="Create a secure password"
                autoComplete="new-password"
              />
            </Field>

            <div className="requirements" aria-label="Password requirements">
              <Requirement ok={passwordChecks.length} label="8+ characters" />
              <Requirement ok={passwordChecks.upper} label="Uppercase letter" />
              <Requirement ok={passwordChecks.lower} label="Lowercase letter" />
              <Requirement ok={passwordChecks.number} label="Contains a number" />
            </div>

            <Field
              label="Confirm password"
              htmlFor="setup-confirm"
              hint={confirm.length === 0 ? "Passwords must match" : passwordsMatch ? "Passwords match" : "Passwords do not match"}
              hintTone={passwordsMatch ? "success" : "default"}
            >
              <input
                id="setup-confirm"
                type="password"
                value={confirm}
                onChange={(event) => setConfirm(event.target.value)}
                placeholder="Repeat your password"
                autoComplete="new-password"
                aria-invalid={confirm.length > 0 && !passwordsMatch}
              />
            </Field>

            {error && <InlineAlert tone="danger">{error}</InlineAlert>}

            <button type="submit" className="button primary-button full-width" disabled={!canContinue}>
              {saving ? "Creating account..." : "Create administrator"}
              <ArrowRight size={17} />
            </button>
            <p className="form-note"><LockKeyhole size={14} /> Passwords are never stored in clear text. Only an encrypted verifier is persisted.</p>
          </form>
        )}
      </div>

      <div className="auth-footer"><span>AXIOM / FIRST BOOT</span><span>YOUR WORKSPACE STAYS LOCAL</span></div>
    </div>
  );
}

function getPasswordChecks(password: string) {
  return {
    length: password.length >= 8,
    upper: /[A-Z]/.test(password),
    lower: /[a-z]/.test(password),
    number: /[0-9]/.test(password),
  };
}

function Requirement({ ok, label }: { ok: boolean; label: string }) {
  return <span className={`requirement ${ok ? "ok" : ""}`}><i>{ok ? <Check size={11} /> : null}</i>{label}</span>;
}

function LoginScreen({
  theme,
  setTheme,
  onLogin,
}: {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  onLogin: (rememberMe: boolean) => void;
}) {
  const [username, setUsername] = useState(getAdministratorName() === "Administrator" ? "" : getAdministratorName());
  const [password, setPassword] = useState("");
  const [rememberMe, setRememberMe] = useState(() => localStorage.getItem(REMEMBER_PREFERENCE_KEY) !== "0");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [reveal, setReveal] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setLoading(true);

    try {
      const valid = await verifyAdministrator(username, password);

      if (!valid) {
        setError("Incorrect administrator name or password.");
        return;
      }

      onLogin(rememberMe);
    } catch {
      setError("Unable to authenticate with the local AXIOM account.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className={`auth-layout login-layout ${theme}`}>
      <div className="auth-topline"><BrandLockup /><ThemeToggle theme={theme} setTheme={setTheme} /></div>
      <div className="login-shell">
        <section className="login-context">
          <p className="eyebrow">SECURE LOCAL CONTROL</p>
          <h1>Welcome back.</h1>
          <p className="lede">Continue to the workspace that keeps your models, data, and decisions close to home.</p>
          <div className="login-facts">
            <div><ShieldCheck size={16} /><span>Local administrator session</span></div>
            <div><HardDrive size={16} /><span>No cloud account required</span></div>
            <div><Clock3 size={16} /><span>10-minute timeout when remember me is off</span></div>
          </div>
        </section>

        <form className="login-form panel-surface" onSubmit={submit}>
          <div className="form-icon"><KeyRound size={18} /></div>
          <p className="eyebrow">ADMINISTRATOR ACCESS</p>
          <h2>Sign in</h2>
          <p className="form-intro">Use the administrator created during first boot.</p>

          <Field label="Username" htmlFor="login-username">
            <input
              id="login-username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              spellCheck={false}
              placeholder="Administrator"
              autoFocus
            />
          </Field>

          <Field
            label="Password"
            htmlFor="login-password"
            action={
              <button type="button" className="field-action" aria-pressed={reveal} onClick={() => setReveal((value) => !value)}>
                {reveal ? "Hide" : "Show"}
              </button>
            }
          >
            <input
              id="login-password"
              type={reveal ? "text" : "password"}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              placeholder="Password"
            />
          </Field>

          <label className="remember-row">
            <input type="checkbox" checked={rememberMe} onChange={(event) => setRememberMe(event.target.checked)} />
            <span><b>Remember me on this browser</b><small>Keep this browser session remembered, subject to the configured inactivity timeout.</small></span>
          </label>

          {error && <InlineAlert tone="danger" role="alert">{error}</InlineAlert>}

          <button className="button primary-button full-width" type="submit" disabled={loading || !username.trim() || !password}>
            {loading ? "Authenticating..." : "Sign in"}
            <ArrowRight size={17} />
          </button>
          <p className="form-note"><ShieldCheck size={14} /> Passwords are never stored. Remembered sign-in stays in this local browser profile; uncheck the option to use the inactivity timeout.</p>
        </form>
      </div>
      <div className="auth-footer"><span>AXIOM / CONTROL CENTER</span><span>LOCAL · PRIVATE · INSPECTABLE</span></div>
    </div>
  );
}

function Sidebar({
  page,
  setPage,
  mobileOpen,
  closeMobile,
  collapsed,
  toggleCollapsed,
}: {
  page: Page;
  setPage: (page: Page) => void;
  mobileOpen: boolean;
  closeMobile: () => void;
  collapsed: boolean;
  toggleCollapsed: () => void;
}) {
  const [workspaceCatalog, setWorkspaceCatalog] = useState<WorkspaceCatalog | null>(null);
  const [workspaceMenuOpen, setWorkspaceMenuOpen] = useState(false);
  const [workspaceDialog, setWorkspaceDialog] = useState<"create" | "rename" | null>(null);
  const [workspaceNameInput, setWorkspaceNameInput] = useState("");
  const [workspaceBusy, setWorkspaceBusy] = useState(false);
  const [workspaceError, setWorkspaceError] = useState("");
  const workspaceNameRef = useRef<HTMLInputElement>(null);
  const workspaceMenuRef = useRef<HTMLDivElement>(null);

  const activeWorkspace = workspaceCatalog?.workspaces.find(
    (workspace) => workspace.id === workspaceCatalog.active_workspace_id,
  ) ?? workspaceCatalog?.workspaces.find((workspace) => workspace.is_default);

  useEffect(() => {
    let active = true;
    void axiomApi.workspaces().then((catalog) => {
      if (!active) return;
      setWorkspaceCatalog(catalog);
      const rememberedId = localStorage.getItem("axiom-active-workspace");
      if (!rememberedId || !catalog.workspaces.some((workspace) => workspace.id === rememberedId)) {
        localStorage.setItem("axiom-active-workspace", catalog.active_workspace_id);
      }
    }).catch(() => {
      if (!active) return;
      // A removed workspace must not strand the shell on a permanently invalid header.
      if (localStorage.getItem("axiom-active-workspace")) {
        localStorage.removeItem("axiom-active-workspace");
        window.location.reload();
        return;
      }
      setWorkspaceError("Workspace catalog unavailable.");
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const refreshWorkspaceCatalog = () => {
      void axiomApi.workspaces().then(setWorkspaceCatalog).catch(() => {
        setWorkspaceError("Workspace catalog could not be refreshed after the restore operation.");
      });
    };
    window.addEventListener("axiom:workspaces-changed", refreshWorkspaceCatalog);
    return () => window.removeEventListener("axiom:workspaces-changed", refreshWorkspaceCatalog);
  }, []);

  useEffect(() => {
    if (!workspaceMenuOpen) return;
    const closeOnPointer = (event: PointerEvent) => {
      if (event.target instanceof Node && !workspaceMenuRef.current?.contains(event.target)) {
        setWorkspaceMenuOpen(false);
      }
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setWorkspaceMenuOpen(false);
    };
    document.addEventListener("pointerdown", closeOnPointer);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnPointer);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [workspaceMenuOpen]);

  const openWorkspaceDialog = (mode: "create" | "rename") => {
    setWorkspaceNameInput(mode === "rename" ? activeWorkspace?.name ?? "" : "");
    setWorkspaceError("");
    setWorkspaceMenuOpen(false);
    setWorkspaceDialog(mode);
  };

  const saveWorkspace = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const normalized = workspaceNameInput.trim();
    if (!normalized) {
      setWorkspaceError("Enter a workspace name.");
      workspaceNameRef.current?.focus();
      return;
    }
    setWorkspaceBusy(true);
    setWorkspaceError("");
    try {
      if (workspaceDialog === "create") {
        const result = await axiomApi.createWorkspace(normalized);
        localStorage.setItem("axiom-active-workspace", result.workspace.id);
        window.location.reload();
      } else if (workspaceDialog === "rename" && activeWorkspace) {
        const result = await axiomApi.renameWorkspace(activeWorkspace.id, normalized);
        setWorkspaceCatalog((current) => current ? {
          ...current,
          workspaces: current.workspaces.map((workspace) =>
            workspace.id === result.workspace.id ? result.workspace : workspace,
          ),
        } : current);
        setWorkspaceDialog(null);
      }
    } catch (cause) {
      setWorkspaceError(cause instanceof Error ? cause.message : "Workspace could not be saved.");
    } finally {
      setWorkspaceBusy(false);
    }
  };

  const switchWorkspace = (workspaceId: string) => {
    setWorkspaceMenuOpen(false);
    if (workspaceId === workspaceCatalog?.active_workspace_id) return;
    localStorage.setItem("axiom-active-workspace", workspaceId);
    window.location.reload();
  };

  return (
    <>
    <aside className={`sidebar ${mobileOpen ? "is-open" : ""}`} aria-label="Primary navigation">
      <div className="sidebar-head">
        <button
          type="button"
          className="brand-button"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          onClick={toggleCollapsed}
        >
          <AxiomMark />
          <span className="brand-button-copy"><b>AXIOM</b><small>AI ENGINEERING PLATFORM</small></span>
        </button>
        <button type="button" className="icon-button sidebar-close" aria-label="Close navigation" onClick={closeMobile}>
          <PanelLeftClose size={17} />
        </button>
      </div>

      <div className="workspace-menu-wrap" ref={workspaceMenuRef}>
        <button
          type="button"
          className="workspace-switcher"
          aria-haspopup="menu"
          aria-expanded={workspaceMenuOpen}
          aria-label={`Switch workspace. Current workspace: ${activeWorkspace?.name ?? "Loading"}`}
          onClick={() => setWorkspaceMenuOpen((open) => !open)}
        >
          <span className="workspace-avatar">{(activeWorkspace?.name ?? "A").trim().charAt(0).toUpperCase()}</span>
          <span><b>{activeWorkspace?.name ?? "Loading workspace…"}</b><small>{activeWorkspace?.is_default ? "Default workspace" : "Local workspace"}</small></span>
          <ChevronDown size={15} aria-hidden="true" />
        </button>
        {workspaceMenuOpen && (
          <div className="workspace-dropdown" role="menu" aria-label="Workspaces">
            <div className="workspace-dropdown-heading">YOUR WORKSPACES</div>
            {workspaceCatalog?.workspaces.map((workspace) => (
              <button
                key={workspace.id}
                type="button"
                role="menuitemradio"
                aria-checked={workspace.id === workspaceCatalog.active_workspace_id}
                className={`workspace-option ${workspace.id === workspaceCatalog.active_workspace_id ? "active" : ""}`}
                onClick={() => switchWorkspace(workspace.id)}
                disabled={workspace.status !== "ready"}
              >
                <span className="workspace-option-avatar">{workspace.name.charAt(0).toUpperCase()}</span>
                <span className="workspace-option-copy"><b>{workspace.name}</b><small>{workspace.is_default ? "Default · existing project data" : "Isolated local workspace"}</small></span>
                {workspace.id === workspaceCatalog.active_workspace_id && <CircleCheck size={15} aria-label="Current workspace" />}
              </button>
            ))}
            <div className="workspace-dropdown-actions">
              <button type="button" role="menuitem" onClick={() => openWorkspaceDialog("create")}><Plus size={14} /> Create workspace</button>
              <button type="button" role="menuitem" onClick={() => openWorkspaceDialog("rename")} disabled={!activeWorkspace}><Pencil size={14} /> Rename current</button>
            </div>
            {workspaceError && <p className="workspace-dropdown-error" role="status">{workspaceError}</p>}
          </div>
        )}
      </div>

      <nav className="sidebar-nav">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <div key={item.id}>
              {item.section && <div className="nav-section">{item.section}</div>}
              <button
                type="button"
                className={`nav-item ${page === item.id ? "active" : ""}`}
                aria-current={page === item.id ? "page" : undefined}
                onClick={() => setPage(item.id)}
              >
                <Icon size={17} strokeWidth={1.8} />
                <span>{item.label}</span>
              </button>
            </div>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="core-status"><span><i className="status-dot" /> UI shell</span><b>READY</b></div>
        <p>AXIOM / BUILD AI. OWN AI.</p>
      </div>
    </aside>
    {workspaceDialog && (
      <AccessibleDialog
        titleId="workspace-dialog-title"
        descriptionId="workspace-dialog-description"
        onClose={() => { if (!workspaceBusy) setWorkspaceDialog(null); }}
        closeDisabled={workspaceBusy}
        initialFocusRef={workspaceNameRef}
      >
        <form onSubmit={saveWorkspace} className="workspace-dialog-form">
          <div className="dialog-head">
            <div>
              <p className="eyebrow">WORKSPACE MANAGEMENT</p>
              <h2 id="workspace-dialog-title">{workspaceDialog === "create" ? "Create workspace" : "Rename workspace"}</h2>
            </div>
          </div>
          <p id="workspace-dialog-description" className="quiet-note">
            {workspaceDialog === "create"
              ? "Create an isolated local workspace with its own model registry, native model storage, datasets, evaluations, workflow history and saved connector settings. An already-running Ollama service remains a shared local runtime."
              : "Rename this workspace without moving or changing any of its local data."}
          </p>
          <label className="field">
            <span className="field-label-row"><span>Workspace name</span></span>
            <input
              ref={workspaceNameRef}
              value={workspaceNameInput}
              onChange={(event) => setWorkspaceNameInput(event.target.value)}
              maxLength={64}
              autoComplete="off"
              placeholder="e.g. Production models"
              required
            />
          </label>
          {workspaceError && <InlineAlert tone="warning" role="alert">{workspaceError}</InlineAlert>}
          <div className="integration-form-actions">
            <button type="button" className="button secondary-button" onClick={() => setWorkspaceDialog(null)} disabled={workspaceBusy}>Cancel</button>
            <button type="submit" className="button primary-button" disabled={workspaceBusy || !workspaceNameInput.trim()}>
              {workspaceBusy ? "Saving…" : workspaceDialog === "create" ? "Create workspace" : "Save name"}
            </button>
          </div>
        </form>
      </AccessibleDialog>
    )}
    </>
  );
}

function Topbar({
  theme,
  setTheme,
  page,
  username,
  onOpenNavigation,
  onLogout,
  onChangePassword,
  navigate,
  backendStatus,
  backendStale,
  backendLastSuccessAt,
  pendingApiRequests,
  clockNow,
  onRetryBackend,
}: {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  page: Page;
  username: string;
  onOpenNavigation: () => void;
  onLogout: () => void;
  onChangePassword: () => void;
  navigate: (page: Page) => void;
  backendStatus: BackendStatus;
  backendStale: boolean;
  backendLastSuccessAt: number | null;
  pendingApiRequests: number;
  clockNow: number;
  onRetryBackend: () => void;
}) {
  const [query, setQuery] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);
  const [activeResult, setActiveResult] = useState(0);
  const [profileOpen, setProfileOpen] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const meta = pageMeta[page];
  const backendLabel = backendStatus === "checking" ? "CHECKING"
    : backendStatus === "offline" ? "OFFLINE"
      : backendStale ? "STALE" : "ONLINE";
  const backendTone: Tone = backendStatus === "offline" || backendStale
    ? "warning" : backendStatus === "online" ? "success" : "neutral";
  const backendDetail = backendStatus === "offline"
    ? backendLastSuccessAt === null ? "No successful response yet" : `Last success ${Math.max(0, Math.floor((clockNow - backendLastSuccessAt) / 1000))}s ago`
    : backendStale ? "No successful response in the last minute"
      : backendStatus === "checking" ? "Checking local API" : "Local API connected";
  const results = useMemo<CommandPaletteItem[]>(() => {
    const pages: CommandPaletteItem[] = navItems.map((item) => ({
      id: `page:${item.id}`,
      label: item.label,
      description: item.description,
      icon: item.icon,
      page: item.id,
    }));
    const actions: CommandPaletteItem[] = [
      {
        id: "action:theme",
        label: `Switch to ${theme === "dark" ? "light" : "dark"} theme`,
        description: `Change the current ${theme} appearance`,
        icon: theme === "dark" ? Sun : Moon,
        action: () => setTheme(theme === "dark" ? "light" : "dark"),
      },
      {
        id: "action:password",
        label: "Change administrator password",
        description: "Open the local administrator password dialog",
        icon: KeyRound,
        action: onChangePassword,
      },
      {
        id: "action:sign-out",
        label: "Sign out",
        description: "End the current administrator session",
        icon: ArrowUpRight,
        action: onLogout,
      },
    ];
    const normalized = query.trim().toLowerCase();
    if (!normalized) return [...pages.slice(0, 5), ...actions];
    return [...pages, ...actions].filter((item) =>
      `${item.label} ${item.description}`.toLowerCase().includes(normalized)
    );
  }, [query, theme, setTheme, onChangePassword, onLogout]);

  const executeResult = (item: CommandPaletteItem) => {
    if (item.page) navigate(item.page);
    else item.action?.();
    setSearchOpen(false);
    setQuery("");
    searchRef.current?.blur();
  };

  useEffect(() => setActiveResult(0), [query]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        searchRef.current?.focus();
        setSearchOpen(true);
      }

      if (event.key === "Escape") {
        setSearchOpen(false);
        setProfileOpen(false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <header className="topbar">
      <div className="topbar-context">
        <button type="button" className="mobile-menu-button icon-button" aria-label="Open navigation" onClick={onOpenNavigation}>
          <Menu size={18} />
        </button>
        <span className="breadcrumb-root">AXIOM</span><ChevronRight size={14} /><span>{meta.label}</span>
      </div>

      <div className="topbar-actions">
        <div className="command-search">
          <Search size={16} />
          <input
            ref={searchRef}
            value={query}
            placeholder="Search pages and actions"
            aria-label="Search pages and actions"
            role="combobox"
            aria-autocomplete="list"
            aria-haspopup="listbox"
            aria-expanded={searchOpen}
            aria-controls="workspace-search-results"
            aria-activedescendant={searchOpen && results[activeResult]
              ? `command-result-${results[activeResult].id.replaceAll(":", "-")}`
              : undefined}
            aria-describedby="command-palette-keyboard-hint"
            onFocus={() => setSearchOpen(true)}
            onChange={(event) => { setQuery(event.target.value); setSearchOpen(true); }}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                setSearchOpen(false);
                (event.target as HTMLInputElement).blur();
              }
              if (event.key === "ArrowDown" && results.length) {
                event.preventDefault();
                setActiveResult((current) => (current + 1) % results.length);
              }
              if (event.key === "ArrowUp" && results.length) {
                event.preventDefault();
                setActiveResult((current) => (current - 1 + results.length) % results.length);
              }
              if (event.key === "Home" && results.length) {
                event.preventDefault();
                setActiveResult(0);
              }
              if (event.key === "End" && results.length) {
                event.preventDefault();
                setActiveResult(results.length - 1);
              }
              if (event.key === "Enter" && results[activeResult]) {
                event.preventDefault();
                executeResult(results[activeResult]);
              }
            }}
          />
          <kbd><Command size={11} /> K</kbd>
          {searchOpen && (
            <div id="workspace-search-results" className="command-menu" role="listbox" aria-label="Pages and actions">
              <div className="command-menu-label">PAGES AND ACTIONS</div>
              {results.length > 0 ? results.map((item, index) => {
                const Icon = item.icon;
                return (
                  <button
                    type="button"
                    id={`command-result-${item.id.replaceAll(":", "-")}`}
                    role="option"
                    aria-selected={index === activeResult}
                    aria-posinset={index + 1}
                    aria-setsize={results.length}
                    key={item.id}
                    onMouseDown={(event) => event.preventDefault()}
                    onMouseEnter={() => setActiveResult(index)}
                    onClick={() => executeResult(item)}
                  >
                    <Icon size={16} />
                    <span><b>{item.label}</b><small>{item.description}</small></span>
                    {item.page === page && <Check size={15} />}
                  </button>
                );
              }) : <div className="command-empty">No matching pages or actions for "{query}".</div>}
              <div className="command-hint"><kbd>↑↓</kbd> move <kbd>Home/End</kbd> jump <kbd>↵</kbd> run <kbd>esc</kbd> close</div>
            </div>
          )}
          <span id="command-palette-keyboard-hint" className="sr-only">Use Up and Down arrow keys to move through command results, Home or End to jump to the first or last result, Enter to run the selected result, and Escape to close the palette.</span>
          <span id="command-palette-announcement" className="sr-only" role="status" aria-live="polite" aria-atomic="true">
            {searchOpen
              ? results.length === 0
                ? `No pages or actions match ${query.trim() || "the current search"}.`
                : `${results.length} results. ${results[activeResult]?.label ?? results[0].label} selected. Use arrow keys to move, Home or End to jump, Enter to run, and Escape to close.`
              : ""}
          </span>
        </div>
        <div className="global-api-status" role="group" aria-label="Backend connection">
          <span role="status" aria-live="polite" title={backendDetail}>
            <StatusPill tone={backendTone}>{backendLabel}</StatusPill>
          </span>
          <span className="global-api-status-copy">{backendDetail}</span>
          {pendingApiRequests > 0 && (
            <span className="global-api-loading" role="status" aria-live="polite">
              {pendingApiRequests} {pendingApiRequests === 1 ? "REQUEST" : "REQUESTS"} LOADING
            </span>
          )}
          <button type="button" className="global-api-retry" aria-label="Retry backend connection" title="Recheck the local API connection" onClick={onRetryBackend}>
            <RefreshCcw size={13} />
          </button>
        </div>
        <ThemeToggle theme={theme} setTheme={setTheme} />
        <div className="profile-menu">
          <button type="button" className="profile-trigger" aria-expanded={profileOpen} onClick={() => setProfileOpen((value) => !value)}>
            <span className="profile-avatar">{username.charAt(0).toUpperCase()}</span>
            <span className="profile-name">{username}</span>
            <ChevronDown size={14} />
          </button>
          {profileOpen && (
            <div className="profile-dropdown" role="menu">
              <div className="profile-dropdown-head"><small>SIGNED IN AS</small><b>{username}</b></div>
              <button type="button" role="menuitem" onClick={() => { setProfileOpen(false); onChangePassword(); }}><KeyRound size={15} /> Change password</button>
              <button type="button" role="menuitem" className="danger-action" onClick={() => { setProfileOpen(false); onLogout(); }}><ArrowUpRight size={15} /> Sign out</button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

function WorkspacePage({
  page,
  username,
  theme,
  setTheme,
  preferences,
  onSavePreferences,
  setPage,
  onNotify,
  onChangePassword,
}: {
  page: Page;
  username: string;
  theme: Theme;
  setTheme: (theme: Theme) => void;
  preferences: AppPreferences;
  onSavePreferences: (preferences: AppPreferences) => string | null;
  setPage: (page: Page) => void;
  onNotify: (message: string, tone?: Tone) => void;
  onChangePassword: () => void;
}) {
  switch (page) {
    case "optimizer":
      return <AxiomOptimizer />;
    case "quantizer":
      return <AxiomQuantizer />;
    case "dashboard":
      return <Dashboard
        username={username}
        setPage={setPage}
        refreshIntervalSeconds={preferences.lowPowerMode ? 0 : preferences.dashboardRefreshSeconds}
      />;
    case "models":
      return <Models onNotify={onNotify} />;
    case "datasets":
      return <Datasets onNotify={onNotify} />;
    case "training":
      return <Training onNotify={onNotify} />;
    case "workflows":
      return <Workflows onNotify={onNotify} />;
    case "evaluation":
      return <Evaluation onNotify={onNotify} />;
    case "runtime":
      return <Runtime />;
    case "mcp":
      return <MCP onNotify={onNotify} />;
    case "modules":
      return <ModulesPage setPage={setPage} />;
    case "roadmap":
      return <RoadmapPage />;
    case "updates":
      return <SoftwareUpdatesPage onNotify={onNotify} />;
    case "diagnostics":
      return <Diagnostics onNotify={onNotify} />;
    case "api-playground":
      return <ApiPlayground />;
    case "agent-profiles":
      return <FeaturePage page="agent-profiles"><AgentProfiles /></FeaturePage>;
    case "prompt-studio":
      return <FeaturePage page="prompt-studio"><PromptStudioPanel /></FeaturePage>;
    case "logs":
      return <LogsPage />;
    case "settings":
      return <SettingsPage
        theme={theme}
        setTheme={setTheme}
        setPage={setPage}
        onChangePassword={onChangePassword}
        preferences={preferences}
        onSavePreferences={onSavePreferences}
      />;
  }
}

function PageHeader({
  page,
  title,
  description,
  actions,
}: {
  page: Page;
  title: ReactNode;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <div className="page-header">
      <div>
        <p className="eyebrow">{pageMeta[page].kicker}</p>
        <h1>{title}</h1>
        <p className="page-description">{description}</p>
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  );
}

function Dashboard({
  username,
  setPage,
  refreshIntervalSeconds,
}: {
  username: string;
  setPage: (page: Page) => void;
  refreshIntervalSeconds: number;
}) {
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");
  const [models, setModels] = useState<WorkspaceModel[] | null>(null);
  const [datasets, setDatasets] = useState<WorkspaceDataset[] | null>(null);
  const [runtime, setRuntime] = useState<RuntimeSnapshot | null>(null);
  const [events, setEvents] = useState<WorkspaceEvent[] | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const refreshWorkspace = async () => {
    setRefreshing(true);
    const [modelResult, datasetResult, runtimeResult, eventResult] = await Promise.allSettled([
      axiomApi.models(),
      axiomApi.datasets(),
      axiomApi.runtime(),
      axiomApi.events(),
    ]);
    if (modelResult.status === "fulfilled") setModels(modelResult.value);
    if (datasetResult.status === "fulfilled") setDatasets(datasetResult.value);
    if (runtimeResult.status === "fulfilled") setRuntime(runtimeResult.value);
    if (eventResult.status === "fulfilled") setEvents(eventResult.value);
    setRefreshing(false);
  };

  useEffect(() => {
    let active = true;
    const checkHealth = () => {
      axiomApi.health()
        .then((data) => {
          if (active) setApiStatus(data.status === "ok" ? "online" : "offline");
        })
        .catch(() => {
          if (active) setApiStatus("offline");
        });
    };
    checkHealth();
    const timer = refreshIntervalSeconds > 0
      ? window.setInterval(checkHealth, refreshIntervalSeconds * 1000)
      : undefined;
    void refreshWorkspace();
    return () => {
      active = false;
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [refreshIntervalSeconds]);

  const apiLabel = apiStatus === "online" ? "Backend connected" : apiStatus === "checking" ? "Checking backend..." : "Backend unavailable";
  const apiTone: Tone = apiStatus === "online" ? "success" : apiStatus === "checking" ? "neutral" : "warning";
  const runtimeLabel = runtime?.status === "online" ? "Connected" : runtime ? "Not connected" : "Checking";

  return (
    <>
      <PageHeader
        page="dashboard"
        title={<>{getGreeting()}, {username}.</>}
        description="A live view of the local model registry, datasets, hardware, and recent workspace activity."
        actions={<><button type="button" className="button secondary-button" onClick={() => void refreshWorkspace()} disabled={refreshing}><RefreshCcw size={16} /> {refreshing ? "Refreshing" : "Refresh workspace"}</button><button type="button" className="button secondary-button" onClick={() => setPage("diagnostics")}><CircleGauge size={16} /> Diagnostics</button></>}
      />

      <section className="status-strip" aria-label="Workspace status">
        <div className="status-strip-item primary"><StatusPill tone="success">READY</StatusPill><div><b>Local workspace</b><span>Control Center loaded</span></div></div>
        <div className="status-strip-item"><StatusPill tone={apiTone}>{apiStatus === "online" ? "ONLINE" : apiStatus === "checking" ? "CHECKING" : "OFFLINE"}</StatusPill><div><b>AXIOM backend</b><span>{apiLabel}</span></div></div>
        <div className="status-strip-item"><StatusPill tone="neutral">LOCAL</StatusPill><div><b>Session security</b><span>Administrator session active</span></div></div>
      </section>

      <div className="summary-grid">
        <SummaryCard icon={BrainCircuit} label="Model registry" value={models === null ? "—" : String(models.length)} detail={models === null ? "Loading inventory" : models.length ? "Registered locally" : "No models registered"} tone={models?.length ? "success" : "neutral"} />
        <SummaryCard icon={Database} label="Datasets" value={datasets === null ? "—" : String(datasets.length)} detail={datasets === null ? "Loading inventory" : "JSONL files in workspace"} tone={datasets?.length ? "success" : "neutral"} />
        <SummaryCard icon={Cpu} label="Hardware" value={runtime?.hardware.gpu_name || "CPU"} detail={runtime ? `${runtime.hardware.ram_gb.toFixed(1)} GB RAM · ${runtime.hardware.cpu_cores} cores` : "Checking local system"} tone={runtime ? "success" : "neutral"} />
        <SummaryCard icon={RadioTower} label="Inference runtime" value={runtimeLabel} detail="Open Runtime to check local inference readiness" tone={runtime?.status === "online" ? "success" : "warning"} />
      </div>

      <HardwareSnapshotPanel />

      <div className="dashboard-grid">
        <Surface className="activity-surface" title="Recent workspace activity" eyebrow="LOCAL EVENT FEED" action={<StatusPill tone={events?.length ? "success" : "neutral"}>{events ? `${events.length} EVENTS` : "LOADING"}</StatusPill>}>
          {events?.length ? <div className="event-list">{events.slice(0, 5).map((event, index) => <div className="event-row" key={`${event.timestamp}-${index}`}><span className="event-marker" /><div><b>{event.action.replaceAll(".", " / ")}</b><small>{event.detail || "Completed"} · {formatTimestamp(event.timestamp)}</small></div></div>)}</div> : <EmptyState icon={Activity} title={events ? "No workspace activity yet" : "Loading workspace activity"} description={events ? "Register a model, profile a dataset, or create a training plan to start the local event feed." : "The local API event feed is being loaded."} />}
        </Surface>

        <Surface title="Next useful step" eyebrow="ORIENTATION">
          <div className="next-step">
            <div className="next-step-number">01</div>
            <div><h3>{models?.length ? "Build a hardware-aware plan" : "Register a local model"}</h3><p>{models?.length ? "Use the local hardware snapshot to choose a training approach." : "Add a model to the registry, then plan around the hardware available here."}</p><button type="button" className="button small-button primary-button" onClick={() => setPage(models?.length ? "training" : "models")}><ArrowRight size={15} /> {models?.length ? "Open training" : "Open models"}</button></div>
          </div>
          <div className="surface-divider" />
          <div className="inline-meta"><span><TerminalSquare size={14} /> CLI companion</span><code>{models?.length ? "axiom train plan 7 --method qlora" : "axiom model list"}</code></div>
        </Surface>

        <Surface className="module-surface" title="Platform map" eyebrow="WORKSPACE VIEWS" action={<button type="button" className="text-button" onClick={() => setPage("modules")}>All modules <ArrowRight size={15} /></button>}>
          <div className="module-list">{platformModules.map((module) => <ModuleRow key={module.page} module={module} onClick={() => setPage(module.page)} />)}</div>
        </Surface>

        <Surface title="About this workspace" eyebrow="LOCAL FIRST">
          <div className="empty-copy"><h3>{apiStatus === "online" ? "Backend is connected" : "Backend connection required"}</h3><p>Inventory and planning requests use the local AXIOM API. Plans are estimates; this interface does not start training or inference.</p><button type="button" className="text-button" onClick={() => setPage("logs")}>Open event log <ArrowRight size={15} /></button></div>
        </Surface>
      </div>
    </>
  );
}

function SummaryCard({ icon: Icon, label, value, detail, tone }: { icon: LucideIcon; label: string; value: string; detail: string; tone: Tone }) {
  return <div className="summary-card"><div className="summary-card-head"><span>{label}</span><Icon size={17} /></div><strong>{value}</strong><div><StatusPill tone={tone}>{detail}</StatusPill></div></div>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let unit = units[0];
  for (let index = 1; value >= 1024 && index < units.length; index += 1) {
    value /= 1024;
    unit = units[index];
  }
  return `${value.toFixed(1)} ${unit}`;
}

function formatTimestamp(timestamp: string): string {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return timestamp;
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(date);
}

function ModuleRow({ module, onClick }: { module: (typeof platformModules)[number]; onClick: () => void }) {
  const Icon = module.icon;
  return <button type="button" className="module-row" onClick={onClick}><span className="module-icon"><Icon size={17} /></span><span className="module-copy"><b>{module.title}</b><small>{module.description}</small></span><StatusPill tone={module.tone}>{module.state}</StatusPill><ChevronRight size={15} /></button>;
}

function FeaturePage({
  page,
  children,
  actions,
}: {
  page: Exclude<Page, "dashboard">;
  children: ReactNode;
  actions?: ReactNode;
}) {
  const meta = pageMeta[page];
  return <><PageHeader page={page} title={meta.label} description={meta.description} actions={actions} />{children}</>;
}

type ModelRegistrySort = "name" | "source" | "format" | "parameters" | "quantization" | "favorite";
type ModelRegistryFilters = {
  search?: string;
  favorite_only: boolean;
  format?: string;
  tag?: string;
  sort_by: ModelRegistrySort;
  sort_order: "asc" | "desc";
};
type SavedModelRegistryFilter = {
  id: string;
  name: string;
  filters: ModelRegistryFilters;
};

const SAVED_MODEL_FILTERS_KEY = "axiom.saved-model-registry-filters.v1";

function readSavedModelRegistryFilters(): SavedModelRegistryFilter[] {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(SAVED_MODEL_FILTERS_KEY) ?? "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((value): value is SavedModelRegistryFilter => {
      if (!value || typeof value !== "object") return false;
      const item = value as Partial<SavedModelRegistryFilter>;
      return typeof item.id === "string" && typeof item.name === "string"
        && !!item.filters && typeof item.filters === "object"
        && typeof item.filters.favorite_only === "boolean"
        && ["name", "source", "format", "parameters", "quantization", "favorite"].includes(item.filters.sort_by)
        && ["asc", "desc"].includes(item.filters.sort_order);
    }).slice(0, 20);
  } catch {
    return [];
  }
}

function Models({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [models, setModels] = useState<WorkspaceModel[]>([]);
  const [modelTotal, setModelTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [discoveryBusy, setDiscoveryBusy] = useState(false);
  const [discovery, setDiscovery] = useState<{ candidates: WorkspaceModelCandidate[]; truncated: boolean } | null>(null);
  const [inspection, setInspection] = useState<WorkspaceModelInspection | null>(null);
  const [provenance, setProvenance] = useState<WorkspaceModelProvenance | null>(null);
  const [provenanceBusyPath, setProvenanceBusyPath] = useState<string | null>(null);
  const [provenanceError, setProvenanceError] = useState("");
  const [compatibilityReport, setCompatibilityReport] = useState<WorkspaceModelCompatibility | null>(null);
  const [compatibilityBusyId, setCompatibilityBusyId] = useState<string | null>(null);
  const [compatibilityError, setCompatibilityError] = useState("");
  const [runtimeMatrix, setRuntimeMatrix] = useState<WorkspaceRuntimeMatrix | null>(null);
  const [runtimeMatrixBusy, setRuntimeMatrixBusy] = useState(false);
  const [runtimeMatrixError, setRuntimeMatrixError] = useState("");
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const [saving, setSaving] = useState(false);
  const [removing, setRemoving] = useState<WorkspaceModel | null>(null);
  const [removingBusy, setRemovingBusy] = useState(false);
  const [error, setError] = useState("");
  const [formOpen, setFormOpen] = useState(false);
  const [name, setName] = useState("");
  const [source, setSource] = useState("");
  const [format, setFormat] = useState("safetensors");
  const [parameters, setParameters] = useState("");
  const [architecture, setArchitecture] = useState("");
  const [license, setLicense] = useState("");
  const [licenseReview, setLicenseReview] = useState<"unreviewed" | "approved" | "restricted" | "unknown">("unreviewed");
  const [sourceAttribution, setSourceAttribution] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [sourceRevision, setSourceRevision] = useState("");
  const [licenseReviewNotes, setLicenseReviewNotes] = useState("");
  const [quantization, setQuantization] = useState("");
  const [sizeBytes, setSizeBytes] = useState("");
  const [contentSha256, setContentSha256] = useState("");
  const [tags, setTags] = useState("");
  const [workspaceLabels, setWorkspaceLabels] = useState("");
  const [modelSearch, setModelSearch] = useState("");
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [formatFilter, setFormatFilter] = useState("");
  const [tagFilter, setTagFilter] = useState("");
  const [sortBy, setSortBy] = useState<ModelRegistrySort>("name");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("asc");
  const [appliedFilters, setAppliedFilters] = useState<ModelRegistryFilters>({ favorite_only: false, sort_by: "name", sort_order: "asc" });
  const [savedFilterName, setSavedFilterName] = useState("");
  const [savedFilters, setSavedFilters] = useState<SavedModelRegistryFilter[]>(readSavedModelRegistryFilters);
  const importRef = useRef<HTMLInputElement>(null);

  const currentFilters = (): ModelRegistryFilters => ({
    search: modelSearch.trim(),
    favorite_only: favoriteOnly,
    format: formatFilter.trim() || undefined,
    tag: tagFilter.trim() || undefined,
    sort_by: sortBy,
    sort_order: sortOrder,
  });

  const formatMemoryRange = (range: { low: number; high: number } | null) =>
    range ? `${range.low.toFixed(2)}–${range.high.toFixed(2)} GB` : "Unknown";
  const formatMemoryValue = (value: number | null) =>
    value === null ? "Unknown" : `${value.toFixed(2)} GB`;
  const fitTone = (status: string): Tone =>
    status === "likely" ? "success" : status === "tight" ? "warning" : status === "unlikely" ? "danger" : "neutral";

  const refresh = async (filters: ModelRegistryFilters = currentFilters()) => {
    setAppliedFilters(filters);
    setLoading(true);
    setError("");
    try {
      const page = await axiomApi.modelsPage(0, 25, filters);
      setModels(page.models);
      setModelTotal(page.total);
      setHasMore(page.has_more);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Model registry unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const persistSavedFilters = (next: SavedModelRegistryFilter[]) => {
    const bounded = next.slice(0, 20);
    setSavedFilters(bounded);
    try {
      window.localStorage.setItem(SAVED_MODEL_FILTERS_KEY, JSON.stringify(bounded));
    } catch {
      onNotify("Saved filters could not be stored in this browser. Check local storage availability.", "warning");
    }
  };

  const saveCurrentFilter = () => {
    const label = savedFilterName.trim();
    if (!label) {
      onNotify("Enter a name for this saved filter.", "warning");
      return;
    }
    const record: SavedModelRegistryFilter = {
      id: typeof crypto !== "undefined" && typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `filter-${Date.now()}`,
      name: label.slice(0, 60),
      filters: currentFilters(),
    };
    const next = [record, ...savedFilters.filter((item) => item.name.toLocaleLowerCase() !== record.name.toLocaleLowerCase())];
    persistSavedFilters(next);
    setSavedFilterName("");
    onNotify("Model registry filter saved in this browser.", "success");
  };

  const applySavedFilter = (saved: SavedModelRegistryFilter) => {
    const filters: ModelRegistryFilters = {
      search: saved.filters.search ?? "",
      favorite_only: saved.filters.favorite_only,
      format: saved.filters.format || undefined,
      tag: saved.filters.tag || undefined,
      sort_by: saved.filters.sort_by ?? "name",
      sort_order: saved.filters.sort_order ?? "asc",
    };
    setModelSearch(filters.search ?? "");
    setFavoriteOnly(filters.favorite_only);
    setFormatFilter(filters.format ?? "");
    setTagFilter(filters.tag ?? "");
    setSortBy(filters.sort_by);
    setSortOrder(filters.sort_order);
    void refresh(filters);
  };

  useEffect(() => { void refresh(); }, []);
  const discoverLocalModels = async () => {
    setDiscoveryBusy(true);
    setInspection(null);
    setProvenance(null);
    setProvenanceError("");
    try {
      const result = await axiomApi.discoverModels();
      setDiscovery(result);
      onNotify(result.candidates.length ? `Found ${result.candidates.length} local model folder${result.candidates.length === 1 ? "" : "s"}.` : "No local model folders found under models/.", result.candidates.length ? "success" : "neutral");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Local model discovery failed.", "warning");
    } finally {
      setDiscoveryBusy(false);
    }
  };

  const inspectCandidate = async (candidate: WorkspaceModelCandidate) => {
    try {
      const result = await axiomApi.inspectModel(candidate.path);
      setInspection(result.inspection);
      return result.inspection;
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Model inspection failed.", "warning");
      return null;
    }
  };

  const inspectCandidateProvenance = async (candidate: WorkspaceModelCandidate) => {
    setProvenanceBusyPath(candidate.path);
    setProvenanceError("");
    setProvenance(null);
    try {
      const registered = models.find((model) =>
        model.source === candidate.path || model.source === `models/${candidate.path}`,
      );
      const result = await axiomApi.inspectModelProvenance(candidate.path, registered?.id);
      setProvenance(result.provenance);
    } catch (cause) {
      setProvenanceError(cause instanceof Error ? cause.message : "Model provenance inspection failed.");
    } finally {
      setProvenanceBusyPath(null);
    }
  };

  const inspectCompatibility = async (model: WorkspaceModel) => {
    setCompatibilityBusyId(model.id);
    setCompatibilityError("");
    setCompatibilityReport(null);
    try {
      const result = await axiomApi.modelCompatibility(model.id);
      setCompatibilityReport(result.report);
    } catch (cause) {
      setCompatibilityError(cause instanceof Error ? cause.message : "Hardware fit report could not be generated.");
    } finally {
      setCompatibilityBusyId(null);
    }
  };

  const loadRuntimeMatrix = async (forceRefresh = false) => {
    setRuntimeMatrixBusy(true);
    setRuntimeMatrixError("");
    try {
      const result = await axiomApi.modelRuntimeMatrix(forceRefresh);
      setRuntimeMatrix(result.matrix);
    } catch (cause) {
      setRuntimeMatrixError(cause instanceof Error ? cause.message : "Local runtime evidence could not be collected.");
    } finally {
      setRuntimeMatrixBusy(false);
    }
  };

  const useCandidateMetadata = async (candidate: WorkspaceModelCandidate) => {
    const result = await inspectCandidate(candidate);
    if (!result) return;
    const fallbackName = candidate.path === "." ? "Local model" : candidate.path.split("/").filter(Boolean).at(-1) || "Local model";
    setName(fallbackName);
    setSource(candidate.path === "." ? "models" : `models/${candidate.path}`);
    setFormat(result.model_format.toLowerCase());
    setArchitecture(result.architecture || "");
    setParameters(result.parameter_count ? `${(result.parameter_count / 1_000_000_000).toFixed(1)}B` : "");
    setSizeBytes(String(result.weight_size_bytes));
    setContentSha256("");
    setFormOpen(true);
  };

  const loadMore = async () => {
    setLoadingMore(true);
    try {
      const page = await axiomApi.modelsPage(models.length, 25, appliedFilters);
      setModels((current) => [...current, ...page.models]);
      setModelTotal(page.total);
      setHasMore(page.has_more);
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "More models could not be loaded.", "warning");
    } finally {
      setLoadingMore(false);
    }
  };

  const addModel = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const normalizedSize = sizeBytes.trim();
    const parsedSizeBytes = normalizedSize ? Number(normalizedSize) : null;
    if (normalizedSize && (!/^\d+$/.test(normalizedSize) || parsedSizeBytes === null || !Number.isSafeInteger(parsedSizeBytes))) {
      onNotify("Weight size must be a non-negative whole number of safe integer bytes.", "warning");
      return;
    }
    const digest = contentSha256.trim();
    if (digest && !/^[a-f0-9]{64}$/i.test(digest)) {
      onNotify("Content SHA-256 must contain exactly 64 hexadecimal characters.", "warning");
      return;
    }
    setSaving(true);
    try {
      await axiomApi.addModel({
        name,
        source,
        format,
        parameters: parameters.trim() || null,
        architecture: architecture.trim() || null,
        license: license.trim() || null,
        license_review: licenseReview,
        source_attribution: sourceAttribution.trim() || null,
        source_url: sourceUrl.trim() || null,
        source_revision: sourceRevision.trim() || null,
        license_review_notes: licenseReviewNotes.trim() || null,
        quantization: quantization.trim() || null,
        size_bytes: parsedSizeBytes,
        content_sha256: digest || null,
        tags: [...new Set(tags.split(",").map((tag) => tag.trim()).filter(Boolean))],
        workspace_labels: [...new Set(workspaceLabels.split(",").map((label) => label.trim()).filter(Boolean))],
        favorite: false,
      });
      setName("");
      setSource("");
      setParameters("");
      setArchitecture("");
      setLicense("");
      setLicenseReview("unreviewed");
      setSourceAttribution("");
      setSourceUrl("");
      setSourceRevision("");
      setLicenseReviewNotes("");
      setQuantization("");
      setSizeBytes("");
      setContentSha256("");
      setTags("");
      setWorkspaceLabels("");
      setFormOpen(false);
      onNotify("Model registered in the local AXIOM inventory.", "success");
      await refresh();
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Model registration failed.", "warning");
    } finally {
      setSaving(false);
    }
  };

  const toggleFavorite = async (model: WorkspaceModel) => {
    try {
      const result = await axiomApi.updateModel(model.id, { favorite: !model.favorite });
      setModels((current) => current.map((item) => item.id === model.id ? result.model : item));
      if (favoriteOnly || sortBy === "favorite") await refresh();
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Favorite could not be updated.", "warning");
    }
  };

  const removeModel = async () => {
    if (!removing) return;
    setRemovingBusy(true);
    try {
      const result = await axiomApi.removeModel(removing.id);
      onNotify(`${result.removed.name} removed from registry. Local weights were not deleted.`, "success");
      setRemoving(null);
      await refresh();
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Model could not be removed.", "warning");
    } finally {
      setRemovingBusy(false);
    }
  };

  const exportModels = async () => {
    try {
      const payload = await axiomApi.exportModels();
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      downloadBlob(blob, "axiom-model-registry.json");
      onNotify("Model registry export downloaded.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Model registry export failed.", "warning");
    }
  };

  const importModels = async (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error("Import files must be 4 MB or smaller.");
      const payload = JSON.parse(await file.text()) as { schema_version?: unknown; models?: unknown };
      if (payload.schema_version !== 1 || !Array.isArray(payload.models)) {
        throw new Error("Choose an AXIOM model registry export with schema_version 1.");
      }
      const result = await axiomApi.importModels({ schema_version: 1, models: payload.models as WorkspaceModel[] });
      onNotify(`Imported ${result.imported} model records.`, "success");
      await refresh();
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Model registry import failed.", "warning");
    } finally {
      input.value = "";
    }
  };

  const validSizeBytes = !sizeBytes.trim() || (/^\d+$/.test(sizeBytes.trim()) && Number.isSafeInteger(Number(sizeBytes)));
  const validContentSha256 = !contentSha256.trim() || /^[a-f0-9]{64}$/i.test(contentSha256.trim());

  return <FeaturePage page="models" actions={<><button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCcw size={16} /> Refresh</button><button type="button" className="button secondary-button" onClick={() => void discoverLocalModels()} disabled={discoveryBusy}><Search size={15} /> {discoveryBusy ? "Discovering…" : "Discover local"}</button><button type="button" className="button secondary-button" onClick={() => void loadRuntimeMatrix()} disabled={runtimeMatrixBusy}><Network size={15} /> {runtimeMatrixBusy ? "Checking runtimes…" : "Compatibility matrix"}</button><button type="button" className="button secondary-button" onClick={() => void exportModels()}><ArrowDownToLine size={15} /> Export</button><button type="button" className="button secondary-button" onClick={() => importRef.current?.click()}><Upload size={15} /> Import</button><input ref={importRef} type="file" accept="application/json,.json" hidden onChange={(event) => void importModels(event)} /><button type="button" className="button primary-button" onClick={() => setFormOpen((open) => !open)}><Plus size={16} /> Register model</button></>}>
    <div className="info-grid"><InfoCard icon={BrainCircuit} label="Matching models" value={loading ? "—" : String(modelTotal)} detail={loading ? "Loading inventory" : `${models.filter((model) => model.favorite).length} favorites on this page`} tone={modelTotal ? "success" : "neutral"} /><InfoCard icon={HardDrive} label="Storage" value="Local" detail="Registry metadata only" tone="neutral" /><InfoCard icon={SlidersHorizontal} label="Inventory" value={loading ? "—" : String(models.length)} detail={hasMore ? `Showing ${models.length} of ${modelTotal} matches` : "All matching entries loaded"} tone="info" /></div>
    {runtimeMatrixError && <InlineAlert tone="warning" role="alert">{runtimeMatrixError}</InlineAlert>}
    {runtimeMatrix && <Surface title="Format/runtime compatibility" eyebrow="LOCAL VERSION EVIDENCE" action={<button type="button" className="icon-text-button" onClick={() => void loadRuntimeMatrix(true)} disabled={runtimeMatrixBusy}>{runtimeMatrixBusy ? "Refreshing…" : "Refresh evidence"}</button>}>
      <p className="quiet-note">{runtimeMatrix.scope_note} Probed {new Date(runtimeMatrix.probed_at).toLocaleString()}. Results are cached for {runtimeMatrix.cache_ttl_seconds} seconds unless refreshed. No network requests or model loads are performed.</p>
      <div className="module-list">
        {runtimeMatrix.formats.map((formatEntry) => <div className="module-row" key={formatEntry.format}>
          <span className="module-icon"><Network size={16} /></span>
          <span className="module-copy">
            <b>{formatEntry.format}</b>
            <small>{formatEntry.candidates.map((candidate) => `${candidate.runtime_name}: ${candidate.availability.replaceAll("_", " ")}${candidate.version ? ` · ${candidate.version}` : ""}${candidate.version_evidence ? ` · evidence: ${candidate.version_evidence}` : ""} · candidate only`).join("  |  ")}</small>
          </span>
        </div>)}
      </div>
      <p className="quiet-note">Version evidence is taken from bounded local probes. Candidate status is not proof of model loadability or runtime support. {runtimeMatrix.limitations[3]}</p>
    </Surface>}

    <Surface title="Find models" eyebrow="SERVER-SIDE SEARCH AND FILTERS">
      <div className="two-column-grid">
        <label className="field"><span className="field-label-row"><span>Search metadata</span></span><input aria-label="Search model registry" value={modelSearch} onChange={(event) => setModelSearch(event.target.value)} maxLength={160} placeholder="Name, source, architecture, license, or tag" /></label>
        <label className="field"><span className="field-label-row"><span>Exact format</span></span><input aria-label="Exact model format" value={formatFilter} onChange={(event) => setFormatFilter(event.target.value)} maxLength={64} placeholder="gguf, safetensors, pytorch…" /></label>
        <label className="field"><span className="field-label-row"><span>Exact tag</span></span><input aria-label="Exact model tag" value={tagFilter} onChange={(event) => setTagFilter(event.target.value)} maxLength={40} placeholder="local, chat, coding…" /></label>
        <label className="field"><span className="field-label-row"><span>Sort by</span></span><select aria-label="Sort model registry by" value={sortBy} onChange={(event) => setSortBy(event.target.value as ModelRegistrySort)}><option value="name">Name</option><option value="source">Source</option><option value="format">Format</option><option value="parameters">Parameter count</option><option value="quantization">Quantization</option><option value="favorite">Favorite status</option></select></label>
        <label className="field"><span className="field-label-row"><span>Order</span></span><select aria-label="Model sort order" value={sortOrder} onChange={(event) => setSortOrder(event.target.value as "asc" | "desc")}><option value="asc">Ascending</option><option value="desc">Descending</option></select></label>
        <label className="field" style={{ alignSelf: "end" }}><span className="field-label-row"><span>Favorites only</span></span><span style={{ display: "flex", gap: 8, alignItems: "center" }}><input aria-label="Favorites only" type="checkbox" checked={favoriteOnly} onChange={(event) => setFavoriteOnly(event.target.checked)} />Show only favorited models</span></label>
      </div>
      <div className="integration-form-actions"><button type="button" className="button primary-button" onClick={() => void refresh()} disabled={loading}>Apply filters</button><button type="button" className="button secondary-button" onClick={() => { setModelSearch(""); setFavoriteOnly(false); setFormatFilter(""); setTagFilter(""); setSortBy("name"); setSortOrder("asc"); void refresh({ search: "", favorite_only: false, sort_by: "name", sort_order: "asc" }); }} disabled={loading}>Clear filters</button></div>
      <div className="two-column-grid" style={{ marginTop: 18 }}>
        <label className="field"><span className="field-label-row"><span>Save this filter</span></span><input aria-label="Saved filter name" value={savedFilterName} onChange={(event) => setSavedFilterName(event.target.value)} maxLength={60} placeholder="e.g. Favorite GGUF models" /></label>
        <div className="field" style={{ justifyContent: "end" }}><span className="field-label-row"><span>Browser-local presets</span></span><button type="button" className="button secondary-button" onClick={saveCurrentFilter} disabled={!savedFilterName.trim()}>Save current filters</button></div>
      </div>
      {savedFilters.length > 0 && <div className="module-list">{savedFilters.map((saved) => <div className="module-row" key={saved.id}><span className="module-icon"><Star size={15} /></span><span className="module-copy"><b>{saved.name}</b><small>{saved.filters.search || "All names"} · {saved.filters.favorite_only ? "favorites only" : "all favorites"} · {saved.filters.format || "all formats"} · tag: {saved.filters.tag || "any"} · {saved.filters.sort_by} {saved.filters.sort_order}</small></span><button type="button" className="button secondary-button" onClick={() => applySavedFilter(saved)}>Apply</button><button type="button" className="button secondary-button" aria-label={`Delete saved filter ${saved.name}`} onClick={() => persistSavedFilters(savedFilters.filter((item) => item.id !== saved.id))}>Delete</button></div>)}</div>}
      <p className="quiet-note">Search, exact format/tag filters, sorting and pagination run against the registry API. Saved filter presets stay in this browser and contain filter metadata only.</p>
    </Surface>
    {formOpen && <Surface title="Register model metadata" eyebrow="LOCAL REGISTRY">
      <form className="integration-form" onSubmit={(event) => void addModel(event)}>
        <label className="field"><span className="field-label-row"><span>Display name</span></span><input value={name} onChange={(event) => setName(event.target.value)} maxLength={160} required placeholder="Qwen 3 8B" /></label>
        <label className="field"><span className="field-label-row"><span>Source or local path</span></span><input value={source} onChange={(event) => setSource(event.target.value)} maxLength={512} required placeholder="./models/qwen3-8b" /></label>
        <label className="field"><span className="field-label-row"><span>Format</span></span><input value={format} onChange={(event) => setFormat(event.target.value)} maxLength={64} required placeholder="safetensors, gguf, ..." /></label>
        <label className="field"><span className="field-label-row"><span>Architecture</span></span><input value={architecture} onChange={(event) => setArchitecture(event.target.value)} maxLength={160} placeholder="Qwen3ForCausalLM" /></label>
        <label className="field"><span className="field-label-row"><span>Parameters</span></span><input value={parameters} onChange={(event) => setParameters(event.target.value)} maxLength={80} placeholder="8B" /></label>
        <label className="field"><span className="field-label-row"><span>Quantization</span></span><input value={quantization} onChange={(event) => setQuantization(event.target.value)} maxLength={80} placeholder="Q4_K_M" /></label>
        <label className="field"><span className="field-label-row"><span>License</span></span><input value={license} onChange={(event) => setLicense(event.target.value)} maxLength={120} placeholder="Apache-2.0" /></label>
        <label className="field"><span className="field-label-row"><span>License review</span></span><select aria-label="License review state" value={licenseReview} onChange={(event) => setLicenseReview(event.target.value as typeof licenseReview)}><option value="unreviewed">Unreviewed</option><option value="approved">Approved</option><option value="restricted">Restricted</option><option value="unknown">Unknown</option></select></label>
        <label className="field"><span className="field-label-row"><span>Source attribution</span></span><input aria-label="Source attribution" value={sourceAttribution} onChange={(event) => setSourceAttribution(event.target.value)} maxLength={200} placeholder="Publisher, author, or organisation" /></label>
        <label className="field"><span className="field-label-row"><span>Source URL</span></span><input aria-label="Source URL" type="url" value={sourceUrl} onChange={(event) => setSourceUrl(event.target.value)} maxLength={2048} placeholder="https://huggingface.co/org/model" /></label>
        <label className="field"><span className="field-label-row"><span>Source revision</span></span><input aria-label="Source revision" value={sourceRevision} onChange={(event) => setSourceRevision(event.target.value)} maxLength={160} placeholder="Commit, tag, or immutable revision" /></label>
        <label className="field"><span className="field-label-row"><span>License review notes</span></span><input aria-label="License review notes" value={licenseReviewNotes} onChange={(event) => setLicenseReviewNotes(event.target.value)} maxLength={1000} placeholder="Human review notes; not a legal approval" /></label>
        <label className="field"><span className="field-label-row"><span>Weight size (bytes)</span></span><input aria-label="Weight size in bytes" type="number" inputMode="numeric" min="0" step="1" value={sizeBytes} onChange={(event) => setSizeBytes(event.target.value)} placeholder="Known combined weight-file size" aria-invalid={!validSizeBytes} /></label>
        <label className="field"><span className="field-label-row"><span>Content SHA-256</span></span><input aria-label="Content SHA-256" value={contentSha256} onChange={(event) => setContentSha256(event.target.value)} maxLength={64} spellCheck={false} placeholder="Optional 64-character digest" aria-invalid={!validContentSha256} /></label>
        <label className="field"><span className="field-label-row"><span>Tags, comma-separated</span></span><input value={tags} onChange={(event) => setTags(event.target.value)} maxLength={1200} placeholder="chat, local, favorite" /></label>
        <label className="field"><span className="field-label-row"><span>Workspace labels, comma-separated</span></span><input aria-label="Workspace labels" value={workspaceLabels} onChange={(event) => setWorkspaceLabels(event.target.value)} maxLength={1200} placeholder="production, reviewed, team-a" /></label>
        <div className="integration-form-actions"><button type="button" className="button secondary-button" onClick={() => setFormOpen(false)}>Cancel</button><button type="submit" className="button primary-button" disabled={saving || !name.trim() || !source.trim() || !format.trim() || !validSizeBytes || !validContentSha256}>{saving ? "Registering…" : "Save to registry"}</button></div>
      </form>
      <p className="quiet-note">This saves metadata only. It does not download, move, or inspect model files. Registry import accepts AXIOM schema version 1 and never overwrites existing entries.</p>
    </Surface>}
    {discovery && <Surface title="Local model folders" eyebrow="SAFE DISCOVERY">
      <p className="quiet-note">Scans at most 5,000 folders, four levels deep, and reports at most 100 candidates. Symlinked folders and files are skipped. Discovery is limited to models/.</p>
      {discovery.truncated && <Callout tone="warning" title="Discovery was bounded">Some folders may not be listed. Narrow the models/ tree and retry.</Callout>}
      {discovery.candidates.length ? <div className="module-list">{discovery.candidates.map((candidate) => <div className="module-row" key={candidate.path}>
        <span className="module-icon"><HardDrive size={17} /></span><span className="module-copy"><b>{candidate.path === "." ? "models/" : `models/${candidate.path}`}</b><small>{candidate.format} · {candidate.weight_file_count} weight files · {formatBytes(candidate.weight_size_bytes)}{candidate.has_config ? " · config.json" : " · no config"}</small></span>
        <button type="button" className="button secondary-button" onClick={() => void inspectCandidate(candidate)}>Inspect</button><button type="button" className="button secondary-button" onClick={() => void inspectCandidateProvenance(candidate)} disabled={provenanceBusyPath !== null}>{provenanceBusyPath === candidate.path ? "Hashing weights…" : "Inspect provenance"}</button><button type="button" className="button secondary-button" onClick={() => void useCandidateMetadata(candidate)}>Use metadata</button>
      </div>)}</div> : <EmptyState icon={Search} title="No candidate folders found" description="Create a local model folder under models/ with config.json or supported weight files." />}
    </Surface>}
    {inspection && <Surface title="Model inspection summary" eyebrow="LOCAL FILE METADATA" action={<button type="button" className="icon-text-button" onClick={() => setInspection(null)}>Dismiss</button>}>
      <p className="quiet-note">{inspection.path} · {inspection.status}</p>
      <div className="info-grid"><InfoCard icon={BrainCircuit} label="Architecture" value={inspection.architecture || inspection.model_type || "Unknown"} detail={inspection.capabilities.join(" · ")} tone="neutral" /><InfoCard icon={HardDrive} label="Format / weights" value={inspection.model_format} detail={`${formatBytes(inspection.weight_size_bytes)} · ${inspection.has_tokenizer ? "Tokenizer found" : "No tokenizer detected"}`} tone={inspection.weight_size_bytes ? "success" : "warning"} /><InfoCard icon={Cpu} label="Estimated VRAM" value={inspection.estimated_vram_gb === null ? "Unknown" : `${inspection.estimated_vram_gb} GB`} detail={inspection.parameter_count ? `${inspection.parameter_count.toLocaleString()} parameters · estimate only` : "No parameter count available"} tone="info" /></div>
    </Surface>}
    {provenanceError && <InlineAlert tone="warning" role="alert">{provenanceError}</InlineAlert>}
    {provenance && <Surface title="Model provenance and security evidence" eyebrow="LOCAL / READ ONLY" action={<button type="button" className="icon-text-button" onClick={() => setProvenance(null)}>Dismiss</button>}>
      <p className="quiet-note">{provenance.model_directory} · hash status {provenance.hash_evidence.status.replaceAll("_", " ")}</p>
      <div className="info-grid">
        <InfoCard icon={Fingerprint} label="Checkpoint SHA-256" value={provenance.hash_evidence.checkpoint_sha256 ? provenance.hash_evidence.checkpoint_sha256.slice(0, 16) + "…" : "Unavailable"} detail={provenance.hash_evidence.checkpoint_sha256 ? `${provenance.hash_evidence.hashed_file_count} weight files hashed` : `Bound: ${formatBytes(provenance.hash_evidence.maximum_total_weight_bytes)} total / ${provenance.hash_evidence.maximum_weight_files} files`} tone={provenance.hash_evidence.status === "complete" ? "success" : "warning"} />
        <InfoCard icon={FileCode2} label="Detected formats" value={provenance.format_evidence.detected_formats.join(", ") || "Unknown"} detail={`${provenance.format_evidence.weight_file_count} weight files · ${formatBytes(provenance.format_evidence.weight_size_bytes)}`} tone="neutral" />
        <InfoCard icon={FileText} label="License evidence" value={provenance.license_evidence.status.replaceAll("_", " ")} detail={provenance.license_evidence.declared_license ? `Registry claim: ${provenance.license_evidence.declared_license}` : "No declared license"} tone={provenance.license_evidence.files.length ? "success" : "warning"} />
        <InfoCard icon={ShieldCheck} label="Pickle-capable weights" value={provenance.format_evidence.pickle_capable_weight_files_present ? "Present" : "Not detected"} detail="Binary formats are flagged; no weight files were loaded." tone={provenance.format_evidence.pickle_capable_weight_files_present ? "warning" : "neutral"} />
      </div>
      <p className="quiet-note">{provenance.source_evidence.status.replaceAll("_", " ")} · {provenance.source_evidence.note}</p>
      <p className="quiet-note">{provenance.license_evidence.note}</p>
      {provenance.hash_evidence.files.length > 0 && <div className="module-list">{provenance.hash_evidence.files.slice(0, 8).map((file) => <div className="module-row" key={file.path}><span className="module-icon"><Fingerprint size={16} /></span><span className="module-copy"><b>{file.path}</b><small>{file.format} · {formatBytes(file.size_bytes)} · SHA-256 {file.sha256}</small></span></div>)}</div>}
      <p className="quiet-note">
        License evidence inspected: {provenance.license_evidence.files.length.toLocaleString()} of {provenance.license_evidence.candidate_file_count.toLocaleString()} candidate file(s) ({formatBytes(provenance.license_evidence.candidate_total_bytes)} total)
        · per-file cap {formatBytes(provenance.license_evidence.maximum_file_bytes)}
        · aggregate cap {formatBytes(provenance.license_evidence.maximum_total_bytes)} / {provenance.license_evidence.maximum_files} files
      </p>
      {provenance.license_evidence.files.length > 0 && <p className="quiet-note">Local license/notice files: {provenance.license_evidence.files.map((file) => file.path).join(", ")}</p>}
      <p className="quiet-note">Symlinks skipped: {provenance.security_evidence.symlink_files_skipped} files / {provenance.security_evidence.symlink_directories_skipped} directories · network used: no · code executed: no · model weights loaded: no.</p>
      <Callout tone="info" title="Evidence is not authenticity or legal approval">{provenance.scope_note} {provenance.registry_metadata.status === "supplied" ? "Registry source and license fields are user-supplied claims, not independently authenticated." : "Attach registry metadata to the model record to include its declared source and license claims."}</Callout>
    </Surface>}
    {compatibilityError && <InlineAlert tone="warning" role="alert">{compatibilityError}</InlineAlert>}
    {compatibilityReport && <Surface title={`Hardware fit · ${compatibilityReport.model.name}`} eyebrow="MEMORY ESTIMATE · NOT A BENCHMARK" action={<button type="button" className="icon-text-button" onClick={() => setCompatibilityReport(null)}>Dismiss</button>}>
      <p className="quiet-note">{compatibilityReport.scope_note}</p>
      <div className="info-grid">
        <InfoCard icon={HardDrive} label="Weight footprint" value={formatMemoryRange(compatibilityReport.estimated_weight_gb)} detail={compatibilityReport.quantization_bits_per_parameter ? `${compatibilityReport.quantization_bits_per_parameter.low}–${compatibilityReport.quantization_bits_per_parameter.high} bits per parameter (metadata estimate)` : "Quantization/dtype not known"} tone="info" />
        <InfoCard icon={Cpu} label="Runtime memory" value={formatMemoryRange(compatibilityReport.estimated_runtime_memory_gb)} detail="Heuristic range includes allocator/KV-cache/runtime allowance" tone="warning" />
        <InfoCard icon={Database} label="System RAM fit" value={compatibilityReport.system_ram_fit.status.toUpperCase()} detail={`Physical ${formatMemoryValue(compatibilityReport.system_ram_fit.physical_gb)} · budget ${formatMemoryValue(compatibilityReport.system_ram_fit.budget_gb)} after reserve`} tone={fitTone(compatibilityReport.system_ram_fit.status)} />
        <InfoCard icon={Gauge} label="GPU memory fit" value={compatibilityReport.gpu_memory_fit.status.toUpperCase()} detail={`${compatibilityReport.hardware.gpu_name || "GPU not identified"} · budget ${formatMemoryValue(compatibilityReport.gpu_memory_fit.budget_gb)}`} tone={fitTone(compatibilityReport.gpu_memory_fit.status)} />
      </div>
      <div className="two-column-grid" style={{ marginTop: 16 }}>
        <div><p className="eyebrow">FORMAT COMPATIBILITY</p><StatusPill tone={compatibilityReport.format_compatibility.status === "candidate_not_verified" ? "warning" : "neutral"}>{compatibilityReport.format_compatibility.status.replaceAll("_", " ").toUpperCase()}</StatusPill><p>{compatibilityReport.format_compatibility.guidance}</p><p className="quiet-note">Potential runtimes: {compatibilityReport.format_compatibility.likely_runtimes.join(", ") || "unknown"}</p>{compatibilityReport.format_compatibility.matrix.map((entry) => <p className="quiet-note" key={entry.runtime}><b>{entry.runtime}</b> · {entry.status.replaceAll("_", " ")} · {entry.version_evidence ?? "version not queried"} · {entry.reason}</p>)}</div>
        <div><p className="eyebrow">WARNINGS AND ASSUMPTIONS</p><ul>{compatibilityReport.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul><p className="quiet-note">VRAM evidence: {compatibilityReport.hardware.vram_probe}. No runtime load was attempted.</p></div>
      </div>
    </Surface>}
    <Surface title="Model registry" eyebrow="LOCAL INVENTORY">
      {error ? <InlineAlert tone="warning" role="alert">{error}</InlineAlert> : null}
      {loading ? <div className="loading-state" role="status">Loading model registry…</div> : models.length ? <><div className="module-list">{models.map((model) => <div className="module-row model-registry-row" key={model.id}><span className="module-icon"><BrainCircuit size={17} /></span><span className="module-copy"><b>{model.name}</b><small>Source: {model.source} · {model.format}{model.parameters ? ` · ${model.parameters}` : ""}{model.quantization ? ` · ${model.quantization}` : ""}{model.architecture ? ` · ${model.architecture}` : ""}{model.license ? ` · ${model.license}` : ""}{model.size_bytes !== null && model.size_bytes !== undefined ? ` · ${formatBytes(model.size_bytes)}` : ""} · licence review {model.license_review ?? "unreviewed"}{model.source_attribution ? ` · by ${model.source_attribution}` : ""}{model.source_revision ? ` · revision ${model.source_revision}` : ""}{model.tags?.length ? ` · ${model.tags.join(", ")}` : ""}{model.workspace_labels?.length ? ` · Workspace: ${model.workspace_labels.join(", ")}` : ""}</small>{model.source_url ? <a href={model.source_url} target="_blank" rel="noreferrer" className="quiet-note">Source page</a> : null}</span><button type="button" className="icon-button" aria-label={`${model.favorite ? "Remove" : "Add"} ${model.name} ${model.favorite ? "favorite" : "to favorites"}`} title={model.favorite ? "Remove favorite" : "Add favorite"} onClick={() => void toggleFavorite(model)}><Star size={15} fill={model.favorite ? "currentColor" : "none"} /></button><button type="button" className="icon-button" aria-label={`Check hardware fit for ${model.name}`} title={compatibilityBusyId === model.id ? "Checking hardware fit…" : "Estimate hardware fit"} disabled={compatibilityBusyId === model.id} onClick={() => void inspectCompatibility(model)}><Gauge size={15} /></button><button type="button" className="icon-button danger-icon-button" aria-label={`Remove ${model.name} from registry`} title="Remove registry entry" onClick={() => setRemoving(model)}><Trash2 size={15} /></button></div>)}</div>{hasMore && <div className="pagination-actions"><button type="button" className="button secondary-button" onClick={() => void loadMore()} disabled={loadingMore}>{loadingMore ? "Loading…" : "Load more models"}</button></div>}</> : <EmptyState icon={BrainCircuit} title="Registry is empty" description="Register model metadata here or use the CLI. Model files remain where they are." action={<CliReference command="axiom model add my-model local safetensors" />} />}
    </Surface>
    {removing && <ConfirmationDialog titleId="remove-model-title" descriptionId="remove-model-description" eyebrow="CONFIRM REGISTRY CHANGE" title={`Remove ${removing.name}?`} description="This removes only its AXIOM registry metadata. Local model weights will not be deleted." confirmLabel="Remove registry entry" busyLabel="Removing…" busy={removingBusy} onCancel={() => setRemoving(null)} onConfirm={() => void removeModel()} />}
    <ModelStudioPanel />
  </FeaturePage>;
}

const datasetScanPresets = {
  quick: {
    label: "Quick",
    description: "10,000 rows · 8 MB · 256 KB per line",
    limits: { max_bytes: 8 * 1024 * 1024, max_rows: 10_000, max_line_bytes: 256 * 1024 },
  },
  standard: {
    label: "Standard",
    description: "100,000 rows · 64 MB · 1 MB per line",
    limits: { max_bytes: 64 * 1024 * 1024, max_rows: 100_000, max_line_bytes: 1024 * 1024 },
  },
  deep: {
    label: "Deep",
    description: "500,000 rows · 256 MB · 8 MB per line",
    limits: { max_bytes: 256 * 1024 * 1024, max_rows: 500_000, max_line_bytes: 8 * 1024 * 1024 },
  },
} as const;

function Datasets({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [datasets, setDatasets] = useState<WorkspaceDataset[]>([]);
  const [datasetTotal, setDatasetTotal] = useState(0);
  const [datasetOffset, setDatasetOffset] = useState(0);
  const [datasetHasMore, setDatasetHasMore] = useState(false);
  const [datasetTruncated, setDatasetTruncated] = useState(false);
  const [datasetSearchInput, setDatasetSearchInput] = useState("");
  const [datasetSearch, setDatasetSearch] = useState("");
  const [inventoryLoadingMore, setInventoryLoadingMore] = useState(false);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [manifest, setManifest] = useState<DatasetManifest | null>(null);
  const [snapshotHistory, setSnapshotHistory] = useState<DatasetSnapshotHistory | null>(null);
  const [snapshotParentId, setSnapshotParentId] = useState("");
  const [snapshotBusy, setSnapshotBusy] = useState<string | null>(null);
  const [snapshotVerifyBusy, setSnapshotVerifyBusy] = useState<string | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(true);
  const [snapshotError, setSnapshotError] = useState("");
  const [parentManifestSha256, setParentManifestSha256] = useState("");
  const [cleanPreview, setCleanPreview] = useState<DatasetCleaningPreview | null>(null);
  const [comparePaths, setComparePaths] = useState<string[]>([]);
  const [requiredFields, setRequiredFields] = useState("");
  const [expectedTypeRules, setExpectedTypeRules] = useState("");
  const [duplicateKeyFields, setDuplicateKeyFields] = useState("");
  const [duplicateRateThreshold, setDuplicateRateThreshold] = useState("");
  const [textFields, setTextFields] = useState("");
  const [sensitiveFieldRules, setSensitiveFieldRules] = useState("");
  const [ignoredSensitiveFields, setIgnoredSensitiveFields] = useState("");
  const [scanPii, setScanPii] = useState(false);
  const [qualityReport, setQualityReport] = useState<DatasetQualityResult | null>(null);
  const [qualityBusy, setQualityBusy] = useState(false);
  const [scanPreset, setScanPreset] = useState<keyof typeof datasetScanPresets>("standard");
  const [profileBusy, setProfileBusy] = useState<string | null>(null);
  const [manifestBusy, setManifestBusy] = useState<string | null>(null);
  const [cleanPreviewBusy, setCleanPreviewBusy] = useState<string | null>(null);
  const [inventoryBusy, setInventoryBusy] = useState(true);
  const [error, setError] = useState("");

  const refreshSnapshots = async () => {
    setSnapshotLoading(true);
    setSnapshotError("");
    try {
      setSnapshotHistory(await axiomApi.datasetSnapshots());
    } catch (cause) {
      setSnapshotError(cause instanceof Error ? cause.message : "Dataset snapshot history is unavailable.");
    } finally {
      setSnapshotLoading(false);
    }
  };

  useEffect(() => { void refreshSnapshots(); }, []);

  const refresh = async (search = datasetSearchInput.trim()) => {
    setInventoryBusy(true);
    setInventoryLoadingMore(false);
    setError("");
    try {
      const page = await axiomApi.datasetsPage({ limit: 500, offset: 0, search });
      setDatasets(page.datasets);
      setDatasetTotal(page.total);
      setDatasetOffset(page.datasets.length);
      setDatasetHasMore(page.has_more);
      setDatasetTruncated(page.truncated);
      setDatasetSearch(search);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Dataset inventory unavailable.");
    } finally {
      setInventoryBusy(false);
    }
  };

  const loadMoreDatasets = async () => {
    if (!datasetHasMore || inventoryBusy || inventoryLoadingMore) return;
    setInventoryLoadingMore(true);
    setError("");
    try {
      const page = await axiomApi.datasetsPage({
        limit: 500,
        offset: datasetOffset,
        search: datasetSearch,
      });
      setDatasets((current) => [...current, ...page.datasets]);
      setDatasetOffset((current) => current + page.datasets.length);
      setDatasetTotal(page.total);
      setDatasetHasMore(page.has_more);
      setDatasetTruncated(page.truncated);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "More datasets could not be loaded.");
    } finally {
      setInventoryLoadingMore(false);
    }
  };

  useEffect(() => { void refresh(); }, []);

  const parseProfileOptions = () => {
    const parseFields = (value: string) => [...new Set(value.split(",").map((field) => field.trim()).filter(Boolean))];
    const duplicateFields = parseFields(duplicateKeyFields);
    const selectedTextFields = parseFields(textFields);
    const rules = parseFields(sensitiveFieldRules);
    const exclusions = parseFields(ignoredSensitiveFields);
    if ([...duplicateFields, ...selectedTextFields, ...rules, ...exclusions].some((field) => field.length > 160) || [duplicateFields, selectedTextFields, rules, exclusions].some((fields) => fields.length > 100)) {
      onNotify("Use at most 100 profile fields per group, each 160 characters or fewer.", "warning");
      return null;
    }
    const threshold = duplicateRateThreshold.trim() === "" ? null : Number(duplicateRateThreshold);
    if (threshold !== null && (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)) {
      onNotify("Duplicate-rate threshold must be between 0 and 1.", "warning");
      return null;
    }
    return {
      duplicate_key_fields: duplicateFields,
      duplicate_rate_threshold: threshold,
      text_fields: selectedTextFields,
      sensitive_field_rules: rules,
      ignored_sensitive_fields: exclusions,
      scan_pii: scanPii,
    };
  };

  const runProfile = async (path: string) => {
    const options = parseProfileOptions();
    if (!options) return;
    setProfileBusy(path);
    setProfile(null);
    try {
      const report = await axiomApi.profileDataset(path, datasetScanPresets[scanPreset].limits, options);
      setProfile(report);
      onNotify(`Profile ready: ${report.valid_rows.toLocaleString()} valid rows.`, "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dataset profiling failed.", "warning");
    } finally {
      setProfileBusy(null);
    }
  };

  const runManifest = async (path: string) => {
    const parentHash = parentManifestSha256.trim();
    if (parentHash && !/^[0-9a-f]{64}$/i.test(parentHash)) {
      onNotify("Parent manifest must be a 64-character SHA-256 hex digest.", "warning");
      return;
    }
    setManifestBusy(path);
    setManifest(null);
    try {
      setManifest(await axiomApi.datasetManifest(path, datasetScanPresets[scanPreset].limits.max_bytes, parentHash || undefined));
      onNotify("Dataset provenance manifest ready.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dataset manifest failed.", "warning");
    } finally {
      setManifestBusy(null);
    }
  };

  const runSnapshot = async (path: string) => {
    setSnapshotBusy(path);
    setSnapshotError("");
    try {
      const result = await axiomApi.createDatasetSnapshot({
        path,
        max_bytes: datasetScanPresets[scanPreset].limits.max_bytes,
        parent_snapshot_id: snapshotParentId || undefined,
      });
      await refreshSnapshots();
      const manifest = result.snapshot.manifest;
      onNotify("Immutable dataset snapshot created · " + manifest.sha256.slice(0, 12) + ".", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dataset snapshot could not be created.", "warning");
    } finally {
      setSnapshotBusy(null);
    }
  };

  const verifySnapshot = async (snapshotId: string) => {
    setSnapshotVerifyBusy(snapshotId);
    try {
      const result = await axiomApi.verifyDatasetSnapshot(snapshotId);
      onNotify(
        result.valid && result.lineage_valid
          ? "Snapshot content hash and lineage verified."
          : "Snapshot integrity verification failed.",
        result.valid && result.lineage_valid ? "success" : "warning",
      );
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Snapshot verification failed.", "warning");
    } finally {
      setSnapshotVerifyBusy(null);
    }
  };

  const runCleaningPreview = async (path: string) => {
    setCleanPreviewBusy(path);
    setCleanPreview(null);
    try {
      setCleanPreview(await axiomApi.previewDatasetCleaning(path, datasetScanPresets[scanPreset].limits));
      onNotify("Cleaning preview ready; no file was written.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dataset cleaning preview failed.", "warning");
    } finally {
      setCleanPreviewBusy(null);
    }
  };

  const runQualityChecks = async () => {
    const options = parseProfileOptions();
    if (!options) return;
    const expectedTypes: Record<string, string> = {};
    const supportedTypes = new Set(["string", "integer", "number", "boolean", "object", "array", "null"]);
    for (const rule of expectedTypeRules.split(/\r?\n/).map((value) => value.trim()).filter(Boolean)) {
      const separator = rule.lastIndexOf("=");
      const field = rule.slice(0, separator).trim();
      const type = rule.slice(separator + 1).trim();
      if (separator < 1 || !field || !supportedTypes.has(type)) {
        onNotify("Use one field=type rule per line with a supported JSON type.", "warning");
        return;
      }
      expectedTypes[field] = type;
    }
    const fields = [...new Set(requiredFields.split(",").map((value) => value.trim()).filter(Boolean))];
    if (fields.length > 100 || Object.keys(expectedTypes).length > 100) {
      onNotify("Use at most 100 required fields and 100 type rules.", "warning");
      return;
    }
    setQualityBusy(true);
    try {
      const report = await axiomApi.datasetQuality({
        paths: comparePaths,
        required_fields: fields,
        expected_types: expectedTypes,
        ...options,
        limits: datasetScanPresets[scanPreset].limits,
      });
      setQualityReport(report);
      const passed = Object.values(report.checks).every((check) => check.passed);
      onNotify(passed ? "Dataset comparison and checks passed." : "Dataset report ready; review the schema differences.", passed ? "success" : "warning");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dataset quality report failed.", "warning");
    } finally {
      setQualityBusy(false);
    }
  };

  const exportQualityReport = () => {
    if (!qualityReport) return;
    const blob = new Blob([JSON.stringify({ generated_at: new Date().toISOString(), ...qualityReport }, null, 2)], { type: "application/json" });
    downloadBlob(blob, "axiom-dataset-quality-report.json");
  };

  const exportManifest = () => {
    if (!manifest) return;
    const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" });
    downloadBlob(blob, `${manifest.file_name}.manifest.json`);
  };

  const exportCleaningPreview = () => {
    if (!cleanPreview) return;
    const blob = new Blob([JSON.stringify(cleanPreview, null, 2)], { type: "application/json" });
    downloadBlob(blob, `${cleanPreview.file_name}.cleaning-preview.json`);
  };

  const clearReports = () => {
    setProfile(null);
    setQualityReport(null);
    setManifest(null);
    setCleanPreview(null);
  };

  return <FeaturePage page="datasets" actions={<div className="dataset-page-actions"><button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={inventoryBusy}><RefreshCcw size={16} /> {inventoryBusy ? "Refreshing" : "Refresh inventory"}</button><button type="button" className="button secondary-button" onClick={clearReports} disabled={(!profile && !qualityReport && !manifest && !cleanPreview) || profileBusy !== null || qualityBusy || manifestBusy !== null || cleanPreviewBusy !== null}><Trash2 size={15} /> Clear reports</button></div>}>
    <div className="info-grid">
      <InfoCard icon={Database} label="Datasets" value={inventoryBusy ? "—" : String(datasets.length)} detail={inventoryBusy ? "Loading inventory" : "JSONL files under data/"} tone={datasets.length ? "success" : "neutral"} />
      <InfoCard icon={CircleAlert} label="Profiler" value="Local" detail="Bounded structural scan" tone="success" />
      <InfoCard icon={BarChart3} label="Privacy review" value={profile?.privacy_review_recommended ? "Recommended" : "On demand"} detail="Field names only; values stay private" tone={profile?.privacy_review_recommended ? "warning" : "neutral"} />
    </div>
    <Surface title="Dataset workspace" eyebrow="INSPECTION QUEUE">
      {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
      <div className="dataset-scan-controls">
        <label htmlFor="dataset-scan-preset">
          <span>Scan budget</span>
          <select id="dataset-scan-preset" value={scanPreset} onChange={(event) => setScanPreset(event.target.value as keyof typeof datasetScanPresets)}>
            {Object.entries(datasetScanPresets).map(([key, preset]) => <option key={key} value={key}>{preset.label}</option>)}
          </select>
        </label>
        <p className="quiet-note">{datasetScanPresets[scanPreset].description}. The API enforces fixed maximums; values are never returned.</p>
      </div>
      <label className="dataset-manifest-parent"><span>Optional parent manifest SHA-256 · link this dataset to an earlier source</span><input value={parentManifestSha256} onChange={(event) => setParentManifestSha256(event.target.value)} maxLength={64} placeholder="Paste a previous manifest digest (leave blank for source)" /></label>
      <label className="dataset-manifest-parent"><span>Optional parent snapshot · link this capture to an earlier immutable snapshot</span>
        <select aria-label="Parent dataset snapshot" value={snapshotParentId} onChange={(event) => setSnapshotParentId(event.target.value)} disabled={snapshotLoading}>
          <option value="">Create a new source snapshot</option>
          {(snapshotHistory?.snapshots ?? []).map((record) => <option key={record.manifest.snapshot_id} value={record.manifest.snapshot_id}>{record.manifest.snapshot_id.slice(0, 12)} · {record.manifest.sha256.slice(0, 12)} · {record.manifest.source_path}</option>)}
        </select>
      </label>
      <div className="dataset-scan-controls">
        <label><span>Search dataset paths</span><input value={datasetSearchInput} onChange={(event) => setDatasetSearchInput(event.target.value)} maxLength={160} placeholder="e.g. train, eval, validation" aria-label="Search dataset paths" /></label>
        <button type="button" className="button secondary-button" onClick={() => void refresh(datasetSearchInput.trim())} disabled={inventoryBusy}><Search size={15} /> Search inventory</button>
      </div>
      {inventoryBusy ? <div className="loading-state" role="status">Scanning the local data directory…</div> : datasets.length ? <div className="module-list">{datasets.map((dataset) => <div className="module-row" key={dataset.path}>
        <span className="module-icon"><Database size={17} /></span>
        <span className="module-copy"><b>{dataset.path}</b><small>JSONL · {formatBytes(dataset.size_bytes)} · local workspace</small></span>
        <div className="module-row-actions"><button type="button" className="button secondary-button" disabled={profileBusy !== null} onClick={() => void runProfile(dataset.path)}>{profileBusy === dataset.path ? "Profiling…" : "Profile"}</button><button type="button" className="button secondary-button" disabled={manifestBusy !== null} onClick={() => void runManifest(dataset.path)}>{manifestBusy === dataset.path ? "Hashing…" : "Manifest"}</button><button type="button" className="button secondary-button" disabled={cleanPreviewBusy !== null} onClick={() => void runCleaningPreview(dataset.path)}>{cleanPreviewBusy === dataset.path ? "Previewing…" : "Preview clean"}</button><button type="button" className="button secondary-button" disabled={snapshotBusy !== null} onClick={() => void runSnapshot(dataset.path)}>{snapshotBusy === dataset.path ? "Snapshotting…" : "Snapshot"}</button></div>
      </div>)}</div> : <EmptyState icon={Database} title="No JSONL datasets found" description="Place a JSONL file under the workspace data/ directory, then refresh. You can inspect any path directly with the CLI." action={<CliReference command="axiom dataset profile ./data/train.jsonl" />} />}
      {!inventoryBusy && datasets.length > 0 && <div className="pagination-actions">
        <small>Showing {datasets.length.toLocaleString()} of {datasetTotal.toLocaleString()} matching datasets</small>
        {datasetHasMore && <button type="button" className="button secondary-button" onClick={() => void loadMoreDatasets()} disabled={inventoryLoadingMore}>{inventoryLoadingMore ? "Loading…" : "Load more datasets"}</button>}
      </div>}
      {datasetTruncated && <InlineAlert tone="warning" role="status">The workspace scan reached its 5,000-entry safety limit. Narrow the search or inspect a subfolder to reduce the scan; entries beyond the cap are not included in this result.</InlineAlert>}
    </Surface>
    <Surface title="Immutable snapshot history" eyebrow="CONTENT-ADDRESSED / HASH-VERIFIED" action={<button type="button" className="button secondary-button" onClick={() => void refreshSnapshots()} disabled={snapshotLoading}>{snapshotLoading ? "Refreshing…" : "Refresh history"}</button>}>
      <p className="quiet-note">Snapshots copy the selected JSONL content into read-only, SHA-256-addressed workspace storage. The append-only manifest index records the content hash and parent lineage; the source dataset is never changed. Snapshot count, per-file size and total stored bytes are bounded.</p>
      {snapshotError && <InlineAlert tone="warning" role="alert">{snapshotError}</InlineAlert>}
      {snapshotLoading ? <div className="loading-state" role="status">Loading immutable snapshot history…</div>
        : snapshotHistory && snapshotHistory.snapshots.length > 0
          ? <div className="module-list">{snapshotHistory.snapshots.map((record) => {
              const manifest = record.manifest;
              return <div className="module-row" key={manifest.snapshot_id}>
                <span className="module-icon"><Database size={17} /></span>
                <span className="module-copy">
                  <b>{manifest.source_path} · {manifest.sha256.slice(0, 16)}</b>
                  <small>{manifest.created_at} · {formatBytes(manifest.file_size_bytes)} · {manifest.parent_snapshot_id ? "derived from " + manifest.parent_snapshot_id.slice(0, 12) : "source snapshot"}</small>
                </span>
                <div className="module-row-actions">
                  <button type="button" className="button secondary-button" disabled={snapshotVerifyBusy !== null} onClick={() => void verifySnapshot(manifest.snapshot_id)}>{snapshotVerifyBusy === manifest.snapshot_id ? "Verifying…" : "Verify"}</button>
                </div>
              </div>;
            })}</div>
          : <EmptyState icon={Database} title="No immutable snapshots yet" description="Create a snapshot from a JSONL dataset above. Identical content is stored once and later snapshots can reference an earlier snapshot as their parent." action={<CliReference command="axiom dataset snapshot ./data/train.jsonl" />} />}
      {snapshotHistory && <p className="quiet-note">{snapshotHistory.total} immutable snapshot(s). Snapshot records are append-only; this page does not offer destructive deletion.</p>}
    </Surface>
    {datasets.length > 0 && <Surface title="Compare and validate" eyebrow="DATASET QUALITY">
      <p className="quiet-note">Select two or three JSONL files. The report compares field presence and observed types; checks never return row values.</p>
      <div className="dataset-quality-selection">
        {datasets.map((dataset) => <label className="dataset-quality-choice" key={dataset.path}>
          <input
            type="checkbox"
            checked={comparePaths.includes(dataset.path)}
            disabled={qualityBusy || (!comparePaths.includes(dataset.path) && comparePaths.length >= 3)}
            onChange={() => setComparePaths((current) => current.includes(dataset.path) ? current.filter((path) => path !== dataset.path) : [...current, dataset.path])}
          />
          <span><b>{dataset.path}</b><small>{formatBytes(dataset.size_bytes)}</small></span>
        </label>)}
      </div>
      <div className="dataset-quality-form">
        <label className="field"><span className="field-label-row"><span>Required fields</span></span><input value={requiredFields} onChange={(event) => setRequiredFields(event.target.value)} maxLength={2000} placeholder="prompt, completion, label" /></label>
        <label className="field"><span className="field-label-row"><span>Expected types, one per line</span></span><textarea value={expectedTypeRules} onChange={(event) => setExpectedTypeRules(event.target.value)} rows={3} maxLength={4000} placeholder={'count=integer\nscore=number\ntext=string'} /></label>
        <label className="field"><span className="field-label-row"><span>Duplicate keys</span></span><input value={duplicateKeyFields} onChange={(event) => setDuplicateKeyFields(event.target.value)} maxLength={2000} placeholder="id, source_id" /></label>
        <label className="field"><span className="field-label-row"><span>Duplicate-rate threshold (0–1)</span></span><input inputMode="decimal" value={duplicateRateThreshold} onChange={(event) => setDuplicateRateThreshold(event.target.value)} maxLength={8} placeholder="0.05" /></label>
        <label className="field"><span className="field-label-row"><span>Text fields for token-length summary</span></span><input value={textFields} onChange={(event) => setTextFields(event.target.value)} maxLength={2000} placeholder="prompt, completion" /></label>
        <label className="field"><span className="field-label-row"><span>Additional sensitive-name rules</span></span><input value={sensitiveFieldRules} onChange={(event) => setSensitiveFieldRules(event.target.value)} maxLength={2000} placeholder="customer_ref, employee_id" /></label>
        <label className="field"><span className="field-label-row"><span>Ignore exact names (false-positive control)</span></span><input value={ignoredSensitiveFields} onChange={(event) => setIgnoredSensitiveFields(event.target.value)} maxLength={2000} placeholder="email_template" /></label>
      </div>
      <label className="dataset-scan-optin"><input type="checkbox" checked={scanPii} onChange={(event) => setScanPii(event.target.checked)} /><span><b>Explicitly scan local values for likely PII</b><small>Off by default. Scans bounded text for email, phone-like, and payment-card patterns; matched values are never returned.</small></span></label>
      <div className="integration-form-actions">
        <button type="button" className="button primary-button" disabled={qualityBusy || comparePaths.length < 2} onClick={() => void runQualityChecks()}>{qualityBusy ? "Comparing…" : `Compare ${comparePaths.length || "datasets"}`}</button>
        {qualityReport && <button type="button" className="button secondary-button" onClick={exportQualityReport}><ArrowDownToLine size={15} /> Export JSON report</button>}
      </div>
    </Surface>}
    {manifest && <Surface title={`Manifest: ${manifest.file_name}`} eyebrow="DATASET PROVENANCE" action={<button type="button" className="button secondary-button" onClick={exportManifest}><ArrowDownToLine size={15} /> Export JSON</button>}>
      <div className="info-grid">
        <InfoCard icon={ShieldCheck} label="Hash status" value={manifest.status.replaceAll("_", " ")} detail={manifest.full_content_hashed ? "Full content SHA-256" : `${formatBytes(manifest.bytes_hashed)} hashed of ${formatBytes(manifest.file_size_bytes)}`} tone={manifest.full_content_hashed ? "success" : "warning"} />
        <InfoCard icon={HardDrive} label="File size" value={formatBytes(manifest.file_size_bytes)} detail={`${manifest.path} · ${manifest.lineage.relation}`} tone="neutral" />
        <InfoCard icon={Clock3} label="Generated" value={new Date(manifest.generated_at).toLocaleString()} detail={manifest.modified_at ? `Modified ${new Date(manifest.modified_at).toLocaleString()}` : "Modification time unavailable"} tone="neutral" />
      </div>
      <div className="dataset-quality-check passed"><b>{manifest.full_content_hashed ? "SHA-256" : manifest.status === "partial" ? "Partial SHA-256" : "Hash unavailable"}</b><small className="manifest-digest">{manifest.sha256 ?? manifest.partial_sha256 ?? "The source changed while it was being read; retry to create a stable checksum."}</small>{manifest.lineage.parent_manifest_sha256 && <small className="manifest-digest">Parent manifest SHA-256: {manifest.lineage.parent_manifest_sha256}</small>}<small>Manifest contains file metadata and checksums only, never dataset values.</small></div>
    </Surface>}
    {cleanPreview && <Surface title={`Cleaning preview: ${cleanPreview.file_name}`} eyebrow="NO-WRITE PREVIEW" action={<button type="button" className="button secondary-button" onClick={exportCleaningPreview}><ArrowDownToLine size={15} /> Export JSON</button>}>
      <Callout tone="success" title="Preview only">No output file was created or changed. The counts simulate the existing JSONL cleaner for the scanned portion; use `axiom dataset clean` only after reviewing.</Callout>
      <div className="info-grid">
        <InfoCard icon={Database} label="Kept rows" value={cleanPreview.kept_rows.toLocaleString()} detail={`${cleanPreview.removed_rows.toLocaleString()} rows removed by current rules`} tone="success" />
        <InfoCard icon={CircleAlert} label="Rewritten rows" value={cleanPreview.rewritten_rows.toLocaleString()} detail="JSON formatting or line-ending normalization" tone={cleanPreview.rewritten_rows ? "warning" : "neutral"} />
        <InfoCard icon={HardDrive} label="Estimated output" value={formatBytes(cleanPreview.estimated_output_bytes)} detail={`${formatBytes(cleanPreview.bytes_scanned)} scanned${cleanPreview.truncated ? " · partial preview" : " · complete scan"}`} tone="neutral" />
      </div>
      <div className="dataset-quality-checks">{cleanPreview.changes.filter((change) => change.rows > 0).map((change) => <div key={change.operation} className="dataset-quality-check passed"><b>{change.operation.replaceAll("_", " ")}</b><small>{change.rows.toLocaleString()} rows</small></div>)}</div>
      {cleanPreview.warnings.map((warning) => <p className="quiet-note" key={warning}>{warning}</p>)}
    </Surface>}
    {qualityReport && <Surface title="Schema comparison report" eyebrow="LOCAL QUALITY REPORT">
      <div className="info-grid">
        <InfoCard icon={Database} label="Datasets" value={String(qualityReport.comparison.dataset_count)} detail="Compared with the same scan budget" tone="neutral" />
        <InfoCard icon={CircleAlert} label="Schema differences" value={qualityReport.comparison.has_differences ? "Found" : "None"} detail="Field presence or observed type" tone={qualityReport.comparison.has_differences ? "warning" : "success"} />
        <InfoCard icon={CircleCheck} label="Validation checks" value={`${Object.values(qualityReport.checks).filter((check) => check.passed).length}/${qualityReport.comparison.dataset_count}`} detail="Required fields and expected types" tone={Object.values(qualityReport.checks).every((check) => check.passed) ? "success" : "warning"} />
      </div>
      <p className="quiet-note">Per-file limits: {qualityReport.limits.max_rows.toLocaleString()} rows · {formatBytes(qualityReport.limits.max_bytes)} · {formatBytes(qualityReport.limits.max_line_bytes)} per line. Truncated profiles may omit later fields.</p>
      <div className="module-list">{qualityReport.comparison.fields.map((field) => <div className="module-row" key={field.name}>
        <span className="module-icon"><BarChart3 size={17} /></span>
        <span className="module-copy"><b>{field.name}{field.possibly_sensitive ? " · review" : ""}</b><small>{field.missing_from.length ? `Missing from: ${field.missing_from.join(", ")}` : `Present in all ${qualityReport.comparison.dataset_count} datasets`} · {Object.entries(field.types_by_dataset).map(([path, types]) => `${path}: ${types.join("/")}`).join(" · ")}</small></span>
        <StatusPill tone={field.missing_from.length || field.type_mismatch ? "warning" : "success"}>{field.missing_from.length || field.type_mismatch ? "REVIEW" : "MATCH"}</StatusPill>
      </div>)}</div>
      <div className="dataset-quality-checks">{Object.entries(qualityReport.checks).map(([path, check]) => <div key={path} className={check.passed ? "dataset-quality-check passed" : "dataset-quality-check failed"}>
        <b>{path} · {check.passed ? "checks passed" : "needs review"}</b>
        {check.missing_fields.length > 0 && <small>Missing required fields: {check.missing_fields.join(", ")}</small>}
        {check.type_mismatches.map((mismatch) => <small key={mismatch.field}>{mismatch.field}: expected {mismatch.expected}, observed {mismatch.observed.join(", ") || "no values"}</small>)}
      </div>)}</div>
      <div className="dataset-quality-checks">{qualityReport.datasets.map(({ path, profile: item }) => <div key={`diagnostics-${path}`} className="dataset-quality-check passed">
        <b>{path} · scan diagnostics</b>
        <small>{item.diagnostics.newline_style} line endings · {item.diagnostics.encoding_errors} UTF-8 errors · {item.diagnostics.malformed_json_rows} malformed JSON · {item.diagnostics.non_object_json_rows} non-object rows{item.truncated ? ` · partial due to ${item.truncation_reasons.join(", ") || "scan limit"}` : ""}</small>
        {item.duplicate_key_summary.fields.length > 0 && <small>Duplicate keys ({item.duplicate_key_summary.fields.join(", ")}): {item.duplicate_key_summary.duplicate_rows}/{item.duplicate_key_summary.eligible_rows} · {(item.duplicate_key_summary.rate * 100).toFixed(2)}%{item.duplicate_key_summary.threshold_exceeded ? " · THRESHOLD EXCEEDED" : ""}</small>}
        {Object.entries(item.text_token_lengths).map(([field, stats]) => <small key={field}>{field} whitespace-token count: {stats.observations} values · {Object.entries(stats.histogram).map(([bucket, count]) => `${bucket}: ${count}`).join(", ") || "no string values"}</small>)}
        {item.pii_scan.opted_in && <small>Local PII scan: {Object.entries(item.pii_scan.matches_by_type).map(([kind, count]) => `${kind.replaceAll("_", " ")}: ${count}`).join(" · ")} · fields: {Object.values(item.pii_scan.fields_by_type).flat().join(", ") || "none"} · match values withheld</small>}
      </div>)}</div>
    </Surface>}
    {profile && <Surface title={`Profile: ${profile.file_name}`} eyebrow="JSONL STRUCTURE REPORT" action={<button type="button" className="icon-text-button" onClick={() => setProfile(null)}>Clear report</button>}>
      <div className="info-grid">
        <InfoCard icon={Database} label="Valid rows" value={profile.valid_rows.toLocaleString()} detail="JSON object rows" tone="success" />
        <InfoCard icon={CircleAlert} label="Invalid rows" value={profile.invalid_rows.toLocaleString()} detail={`${profile.empty_rows} blank · ${profile.overlong_rows} oversized`} tone={profile.invalid_rows ? "warning" : "success"} />
        <InfoCard icon={RefreshCcw} label="Duplicates" value={profile.duplicate_rows.toLocaleString()} detail="Repeated valid rows" tone={profile.duplicate_rows ? "warning" : "neutral"} />
      </div>
      <p className="quiet-note">Scanned {formatBytes(profile.bytes_scanned)} of {formatBytes(profile.file_size_bytes)} across {profile.lines_scanned.toLocaleString()} lines{profile.truncated ? ` · Partial report: ${profile.truncation_reasons.join(", ") || "scan limit reached"}` : " · Complete scan"}. Limits: {profile.limits.max_rows.toLocaleString()} rows · {formatBytes(profile.limits.max_bytes)} · {formatBytes(profile.limits.max_line_bytes)} per line.</p>
      <div className="dataset-quality-check passed"><b>Scan diagnostics</b><small>{profile.diagnostics.newline_style} line endings · {profile.diagnostics.encoding_errors} UTF-8 errors · {profile.diagnostics.malformed_json_rows} malformed JSON · {profile.diagnostics.non_object_json_rows} non-object rows{profile.truncated_field_names ? ` · ${profile.truncated_field_names} field names shortened` : ""}</small>{profile.duplicate_key_summary.fields.length > 0 && <small>Duplicate keys ({profile.duplicate_key_summary.fields.join(", ")}): {profile.duplicate_key_summary.duplicate_rows}/{profile.duplicate_key_summary.eligible_rows} · {(profile.duplicate_key_summary.rate * 100).toFixed(2)}%{profile.duplicate_key_summary.threshold_exceeded ? " · THRESHOLD EXCEEDED" : ""}</small>}{Object.entries(profile.text_token_lengths).map(([field, stats]) => <small key={field}>{field} whitespace-token count: {stats.observations} values · {Object.entries(stats.histogram).map(([bucket, count]) => `${bucket}: ${count}`).join(", ") || "no string values"}</small>)}<small>Sensitive-name rules: {profile.sensitive_field_rules.length ? profile.sensitive_field_rules.join(", ") : "built-in defaults"} · exclusions: {profile.ignored_sensitive_fields.join(", ") || "none"}</small></div>
      {profile.privacy_review_recommended && <Callout tone="warning" title="Privacy review recommended">Potentially sensitive field names: {profile.possibly_sensitive_fields.join(", ")}. Raw dataset values are not returned.</Callout>}
      {profile.pii_scan.opted_in && <Callout tone={Object.values(profile.pii_scan.matches_by_type).some((count) => count > 0) ? "warning" : "success"} title={Object.values(profile.pii_scan.matches_by_type).some((count) => count > 0) ? "Likely PII patterns detected" : "No likely PII patterns detected"}>{Object.entries(profile.pii_scan.matches_by_type).map(([kind, count]) => `${kind.replaceAll("_", " ")}: ${count}`).join(" · ")} · fields: {Object.entries(profile.pii_scan.fields_by_type).flatMap(([kind, fields]) => fields.map((field) => `${field} (${kind.replaceAll("_", " ")})`)).join(", ") || "none"}. Values scanned: {profile.pii_scan.values_scanned.toLocaleString()}; {profile.pii_scan.long_values_skipped} long values skipped; matched text is never shown. This heuristic scan is not a guarantee of detection.</Callout>}
      {profile.warnings.map((warning) => <p className="quiet-note" key={warning}>{warning}</p>)}
      <div className="module-list">{profile.fields.map((field) => <div className="module-row" key={field.name}>
        <span className="module-icon"><BarChart3 size={17} /></span>
        <span className="module-copy"><b>{field.name}{field.possibly_sensitive ? " · review" : ""}</b><small>{field.occurrences} values · {field.null_count} null · types: {Object.entries(field.types).map(([kind, count]) => `${kind} ${count}`).join(", ")}</small></span>
        <small>{(field.null_rate * 100).toFixed(1)}% null</small>
      </div>)}</div>
    </Surface>}
  </FeaturePage>;
}

function Training({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [parameterBillions, setParameterBillions] = useState("7");
  const [method, setMethod] = useState("auto");
  const [seed, setSeed] = useState("42");
  const [plan, setPlan] = useState<TrainingPlanResult | null>(null);
  const [hardware, setHardware] = useState<RuntimeSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [savingExperiment, setSavingExperiment] = useState(false);
  const [savedExperimentId, setSavedExperimentId] = useState("");
  const [savedPlans, setSavedPlans] = useState<WorkspaceExperiment[]>([]);
  const [savedPlansLoading, setSavedPlansLoading] = useState(false);
  const [snapshotRecordId, setSnapshotRecordId] = useState("");
  const [snapshot, setSnapshot] = useState<ReproduciblePlanSnapshot | null>(null);
  const [comparisonLeftId, setComparisonLeftId] = useState("");
  const [comparisonRightId, setComparisonRightId] = useState("");
  const [planDiff, setPlanDiff] = useState<SavedPlanDiff | null>(null);
  const [planToolsBusy, setPlanToolsBusy] = useState(false);
  const [error, setError] = useState("");

  const refreshSavedPlans = useCallback(async () => {
    setSavedPlansLoading(true);
    try {
      const page = await axiomApi.experimentsPage({ limit: 100, offset: 0 });
      setSavedPlans(page.experiments);
      setComparisonLeftId((current) => current || page.experiments[1]?.id || page.experiments[0]?.id || "");
      setComparisonRightId((current) => current || page.experiments[0]?.id || "");
      setSnapshotRecordId((current) => current || page.experiments[0]?.id || "");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Saved plan history unavailable.");
    } finally {
      setSavedPlansLoading(false);
    }
  }, []);

  useEffect(() => {
    axiomApi.runtime().then(setHardware).catch(() => setHardware(null));
    void refreshSavedPlans();
  }, [refreshSavedPlans]);

  const createPlan = async () => {
    const size = Number(parameterBillions);
    if (!Number.isFinite(size) || size <= 0 || size > 1000) {
      setError("Enter a model size between 0 and 1000 billion parameters.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const result = await axiomApi.trainingPlan(size, method);
      setPlan(result);
      onNotify(`Training plan ready: ${result.method}, ${result.fits_hardware === null ? "hardware fit unknown" : result.fits_hardware ? "estimated to fit" : "may not fit"}.`, result.fits_hardware === null ? "neutral" : result.fits_hardware ? "success" : "warning");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Training plan unavailable.");
    } finally {
      setBusy(false);
    }
  };

  const saveExperiment = async () => {
    if (!plan) return;
    const seedValue = Number(seed);
    if (!Number.isSafeInteger(seedValue) || seedValue < 0 || seedValue > 4_294_967_295) {
      setError("Enter a whole-number reproducibility seed from 0 to 4294967295.");
      return;
    }
    setSavingExperiment(true);
    setError("");
    try {
      const result = await axiomApi.createExperiment({
        name: `${parameterBillions}B ${plan.method} plan`,
        parameter_billions: Number(parameterBillions),
        method,
        seed: seedValue,
        plan_snapshot: plan,
      });
      setSavedExperimentId(result.experiment.id);
      setSnapshotRecordId(result.experiment.id);
      setComparisonRightId(result.experiment.id);
      setSnapshot(null);
      setPlanDiff(null);
      await refreshSavedPlans();
      onNotify("Plan saved to persistent experiment history. No job was started.", "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Experiment could not be saved.");
    } finally {
      setSavingExperiment(false);
    }
  };

  const printSavedPlan = async () => {
    if (!snapshotRecordId) return;
    setPlanToolsBusy(true);
    setError("");
    setPlanDiff(null);
    try {
      const result = await axiomApi.reproducibleExperiment(snapshotRecordId);
      setSnapshot(result.snapshot);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Saved plan snapshot could not be printed.");
    } finally {
      setPlanToolsBusy(false);
    }
  };

  const compareSavedPlans = async () => {
    if (!comparisonLeftId || !comparisonRightId) return;
    setPlanToolsBusy(true);
    setError("");
    setSnapshot(null);
    try {
      const result = await axiomApi.diffExperiments(comparisonLeftId, comparisonRightId);
      setPlanDiff(result.diff);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Saved plan snapshots could not be compared.");
    } finally {
      setPlanToolsBusy(false);
    }
  };

  const copySavedSnapshot = async () => {
    if (!snapshot) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(snapshot, null, 2));
      onNotify("Canonical plan snapshot copied as JSON.", "success");
    } catch {
      setError("Clipboard access was unavailable. Select and copy the JSON snapshot below.");
    }
  };

  const downloadSavedSnapshot = () => {
    if (!snapshot) return;
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: "application/vnd.axiom.training-plan+json" });
    const objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = `axiom-training-plan-${snapshot.fingerprint.value.slice(0, 12)}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
    onNotify("Reproducibility manifest downloaded as canonical JSON.", "success");
  };

  return <FeaturePage page="training" actions={<button type="button" className="button primary-button" onClick={() => void createPlan()} disabled={busy}><Play size={16} /> {busy ? "Building plan…" : "Build plan"}</button>}>
    <div className="info-grid">
      <InfoCard icon={Zap} label="Method" value={plan?.method.toUpperCase() || method.toUpperCase()} detail={plan ? plan.precision : "Choose a planning method"} tone={plan?.fits_hardware === true ? "success" : "neutral"} />
      <InfoCard icon={Cpu} label="Detected hardware" value={hardware?.hardware.gpu_name || "GPU not detected"} detail={hardware ? `${hardware.hardware.ram_gb.toFixed(1)} GB RAM · ${hardware.hardware.vram_gb === null ? "Unknown GPU memory" : `${hardware.hardware.vram_gb} GB VRAM`}` : "Hardware unavailable"} tone={hardware?.hardware.cuda_available ? "success" : "warning"} />
      <InfoCard icon={TimerReset} label="Execution" value="Plan + LoRA" detail="Optional local fine-tuning panel below" tone="info" />
    </div>
    <div className="two-column-grid">
      <Surface title="Plan inputs" eyebrow="HARDWARE-AWARE ESTIMATE">
        <label className="field"><span className="field-label-row"><span>Model size (billions of parameters)</span></span><input type="number" min="0.1" max="1000" step="0.1" value={parameterBillions} onChange={(event) => { setParameterBillions(event.target.value); setPlan(null); setSavedExperimentId(""); }} /></label>
        <label className="field"><span className="field-label-row"><span>Training method</span></span><select value={method} onChange={(event) => { setMethod(event.target.value); setPlan(null); setSavedExperimentId(""); }}><option value="auto">Automatic</option><option value="qlora">QLoRA</option><option value="lora">LoRA</option><option value="full">Full fine-tuning</option></select></label>
        <label className="field"><span className="field-label-row"><span>Reproducibility seed (metadata only)</span></span><input aria-label="Reproducibility seed (metadata only)" type="number" min="0" max="4294967295" step="1" value={seed} onChange={(event) => setSeed(event.target.value)} /></label>
        <p className="quiet-note">The seed is saved in the provenance manifest only; it does not seed a runtime or start training. The estimate uses detected GPU memory when available. Actual LoRA execution is available below when the optional Transformers/PEFT runtime is installed.</p>
        {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
        <button type="button" className="button primary-button" onClick={() => void createPlan()} disabled={busy}><Play size={15} /> {busy ? "Building plan…" : "Generate plan"}</button>
      </Surface>
      <Surface title="Plan result" eyebrow={plan ? "ESTIMATE · NOT A BENCHMARK" : "READY WHEN YOU ARE"}>
        {plan ? <>
          <div className="diagnostic-row"><span className={`diagnostic-icon ${plan.fits_hardware === true ? "success" : plan.fits_hardware === false ? "warning" : "neutral"}`}><Cpu size={16} /></span><div><b>{plan.fits_hardware === null ? "Hardware fit unknown" : plan.fits_hardware ? "Estimated to fit" : "May not fit"}</b><span>{plan.reason}</span></div><StatusPill tone={plan.fits_hardware === null ? "neutral" : plan.fits_hardware ? "success" : "warning"}>{plan.fits_hardware === null ? "UNKNOWN" : plan.fits_hardware ? "ESTIMATE" : "REVIEW"}</StatusPill></div>
          <div className="plan-result-grid">
            <div><small>Precision</small><b>{plan.precision}</b></div>
            <div><small>Estimated VRAM</small><b>{plan.estimated_vram_gb === null ? "Unknown" : `${plan.estimated_vram_gb.toFixed(2)} GB`}</b></div>
            <div><small>Batch size</small><b>{plan.batch_size}</b></div>
            <div><small>Gradient accumulation</small><b>{plan.gradient_accumulation}</b></div>
            <div><small>Sequence length</small><b>{plan.sequence_length.toLocaleString()}</b></div>
            <div><small>Learning rate</small><b>{plan.learning_rate}</b></div>
          </div>
          <CliReference command={`axiom train plan ${parameterBillions} --method ${plan.method}`} />
          <div className="experiment-save-row">
            <button type="button" className="button secondary-button" onClick={() => void saveExperiment()} disabled={savingExperiment}>
              {savingExperiment ? "Saving plan…" : savedExperimentId ? "Save another snapshot" : "Save to experiment history"}
            </button>
            {savedExperimentId && <span className="quiet-note">Saved · {savedExperimentId.slice(0, 12)}</span>}
          </div>
        </> : <EmptyState icon={Hammer} title="No plan generated" description="Choose a model size and method to receive a reproducible hardware-aware starting point." action={<CliReference command="axiom train plan 7 --method qlora" />} />}
      </Surface>
    </div>
    <Surface title="Saved plan tools" eyebrow="REPRODUCIBLE SNAPSHOTS · FIELD-LEVEL DIFF">
      <p className="quiet-note">Print or download a stable JSON document with the saved inputs, hardware, planner and software versions, seed metadata, and estimate. Compare snapshots without recalculating either plan. A fingerprint identifies the recorded content; it is not a training-run or benchmark result.</p>
      <div className="settings-preference-grid">
        <label className="field settings-field">
          <span className="field-label-row"><span>Print saved snapshot</span></span>
          <select aria-label="Saved plan to print" value={snapshotRecordId} onChange={(event) => { setSnapshotRecordId(event.target.value); setSnapshot(null); }}>
            <option value="">Choose a saved plan</option>
            {savedPlans.map((record) => <option key={record.id} value={record.id}>{record.name} · {record.id.slice(0, 8)}</option>)}
          </select>
        </label>
        <div className="settings-field">
          <span className="field-label-row"><span>Reproducible output</span></span>
          <button type="button" className="button secondary-button" onClick={() => void printSavedPlan()} disabled={!snapshotRecordId || planToolsBusy}><FileCode2 size={15} /> Print canonical JSON</button>
        </div>
      </div>
      <div className="surface-divider" />
      <div className="settings-preference-grid">
        <label className="field settings-field">
          <span className="field-label-row"><span>Compare baseline</span></span>
          <select aria-label="Baseline saved plan" value={comparisonLeftId} onChange={(event) => { setComparisonLeftId(event.target.value); setPlanDiff(null); }}>
            <option value="">Choose baseline</option>
            {savedPlans.map((record) => <option key={record.id} value={record.id}>{record.name} · {record.id.slice(0, 8)}</option>)}
          </select>
        </label>
        <label className="field settings-field">
          <span className="field-label-row"><span>Compare against</span></span>
          <select aria-label="Comparison saved plan" value={comparisonRightId} onChange={(event) => { setComparisonRightId(event.target.value); setPlanDiff(null); }}>
            <option value="">Choose comparison</option>
            {savedPlans.map((record) => <option key={record.id} value={record.id}>{record.name} · {record.id.slice(0, 8)}</option>)}
          </select>
        </label>
      </div>
      <div className="settings-save-row">
        <button type="button" className="button secondary-button" onClick={() => void compareSavedPlans()} disabled={!comparisonLeftId || !comparisonRightId || planToolsBusy}><GitBranch size={15} /> Diff saved plans</button>
        <button type="button" className="button secondary-button" onClick={() => void refreshSavedPlans()} disabled={savedPlansLoading || planToolsBusy}><RefreshCcw size={15} /> Refresh history</button>
      </div>
      {savedPlansLoading && <p className="quiet-note">Loading saved plan history…</p>}
      {!savedPlansLoading && savedPlans.length === 0 && <EmptyState icon={FileCode2} title="No saved snapshots" description="Generate and save a plan to enable reproducible printing and comparisons." />}
      {snapshot && <div className="surface-divider">
        <div className="setting-row">
          <div><b>Saved plan fingerprint</b><span className="mono-text">{snapshot.fingerprint.value}</span></div>
          <div className="module-row-actions">
            <button type="button" className="button secondary-button" onClick={() => void copySavedSnapshot()}><Copy size={15} /> Copy JSON</button>
            <button type="button" className="button secondary-button" onClick={downloadSavedSnapshot}><ArrowDownToLine size={15} /> Download manifest</button>
          </div>
        </div>
        <pre className="plan-reproducible-json"><code>{JSON.stringify(snapshot, null, 2)}</code></pre>
        <p className="quiet-note">{snapshot.reproducibility.scope_note}</p>
        <p className="quiet-note">{snapshot.execution.scope_note}</p>
      </div>}
      {planDiff && <div className="surface-divider">
        <div className="setting-row"><div><b>{planDiff.identical ? "Snapshots are identical" : `${planDiff.changes.length} recorded field(s) changed`}</b><span>{planDiff.left.fingerprint.slice(0, 16)} → {planDiff.right.fingerprint.slice(0, 16)}</span></div><StatusPill tone={planDiff.identical ? "success" : "warning"}>{planDiff.identical ? "IDENTICAL" : "CHANGED"}</StatusPill></div>
        {planDiff.changes.length > 0 ? <DataTable
           caption="Saved plan field differences"
           rowKey={(change) => change.path}
           rows={planDiff.changes}
           columns={[
             { key: "path", header: "Field", render: (change) => change.path },
             { key: "category", header: "Category", render: (change) => change.category },
             { key: "before", header: "Baseline", render: (change) => change.before_present ? JSON.stringify(change.before) : "Missing" },
             { key: "after", header: "Comparison", render: (change) => change.after_present ? JSON.stringify(change.after) : "Missing" },
           ]}
         /> : <p className="quiet-note">Captured inputs, hardware, planner provenance, and estimates match exactly.</p>}
        <p className="quiet-note">{planDiff.scope_note}</p>
      </div>}
    </Surface>
    <LocalFineTuningPanel />
  </FeaturePage>;
}

function Evaluation({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [experiments, setExperiments] = useState<WorkspaceExperiment[]>([]);
  const [datasets, setDatasets] = useState<WorkspaceDataset[]>([]);
  const [evaluationRuns, setEvaluationRuns] = useState<WorkspaceEvaluationRun[]>([]);
  const [baselineRuns, setBaselineRuns] = useState<WorkspaceEvaluationRun[]>([]);
  const [evaluationTotal, setEvaluationTotal] = useState(0);
  const [evaluationOffset, setEvaluationOffset] = useState(0);
  const [datasetPath, setDatasetPath] = useState("");
  const [predictionField, setPredictionField] = useState("prediction");
  const [referenceField, setReferenceField] = useState("reference");
  const [splitField, setSplitField] = useState("");
  const [splitValue, setSplitValue] = useState("");
  const [sliceField, setSliceField] = useState("");
  const [maxSlices, setMaxSlices] = useState("20");
  const [minSliceSamples, setMinSliceSamples] = useState("5");
  const [modelLabel, setModelLabel] = useState("");
  const [markBaseline, setMarkBaseline] = useState(false);
  const [baselineRunId, setBaselineRunId] = useState("");
  const [evaluationExperimentId, setEvaluationExperimentId] = useState("");
  const [comparisonBaselineExperimentId, setComparisonBaselineExperimentId] = useState("");
  const [comparisonCandidateExperimentId, setComparisonCandidateExperimentId] = useState("");
  const [comparisonMetric, setComparisonMetric] = useState<"exact_match" | "normalized_exact_match" | "token_f1_micro">("token_f1_micro");
  const [experimentComparison, setExperimentComparison] = useState<EvaluationExperimentComparison | null>(null);
  const [comparisonBusy, setComparisonBusy] = useState(false);
  const [regressionMetric, setRegressionMetric] = useState<"exact_match" | "normalized_exact_match" | "token_f1_micro">("token_f1_micro");
  const [regressionTolerance, setRegressionTolerance] = useState("0.05");
  const [evaluationBusy, setEvaluationBusy] = useState(false);
  const [deletingRun, setDeletingRun] = useState<WorkspaceEvaluationRun | null>(null);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [query, setQuery] = useState("");
  const [tagFilter, setTagFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [editing, setEditing] = useState<WorkspaceExperiment | null>(null);
  const [deleting, setDeleting] = useState<WorkspaceExperiment | null>(null);
  const [editName, setEditName] = useState("");
  const [editNotes, setEditNotes] = useState("");
  const [editTags, setEditTags] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const refresh = async (nextOffset = offset) => {
    setLoading(true);
    setError("");
    try {
      const page = await axiomApi.experimentsPage({
        limit: 20,
        offset: nextOffset,
        q: query.trim() || undefined,
        tag: tagFilter.trim() || undefined,
      });
      setExperiments(page.experiments);
      setTotal(page.total);
      setOffset(nextOffset);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Experiment history unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const refreshEvaluationRuns = async (nextOffset = evaluationOffset) => {
    try {
      const [page, allRuns] = await Promise.all([
        axiomApi.evaluationRunsPage(20, nextOffset),
        axiomApi.evaluationRunsPage(1000, 0),
      ]);
      setEvaluationRuns(page.runs);
      setEvaluationTotal(page.total);
      setEvaluationOffset(nextOffset);
      setBaselineRuns(allRuns.runs.filter((run) => run.baseline));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Evaluation reports unavailable.");
    }
  };

  useEffect(() => {
    axiomApi.datasets().then((items) => {
      setDatasets(items);
      setDatasetPath((current) => current || items[0]?.path || "");
    }).catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : "Dataset inventory unavailable.");
    });
    void refreshEvaluationRuns(0);
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => void refresh(0), 180);
    return () => window.clearTimeout(timer);
  }, [query, tagFilter]);

  const beginEdit = (experiment: WorkspaceExperiment) => {
    setEditing(experiment);
    setEditName(experiment.name);
    setEditNotes(experiment.notes ?? "");
    setEditTags(experiment.tags.join(", "));
    setError("");
  };

  const saveMetadata = async () => {
    if (!editing) return;
    setSaving(true);
    setError("");
    try {
      await axiomApi.updateExperiment(editing.id, {
        name: editName,
        notes: editNotes || null,
        tags: [...new Set(editTags.split(",").map((tag) => tag.trim()).filter(Boolean))],
      });
      setEditing(null);
      onNotify("Experiment metadata updated. The saved plan snapshot is unchanged.", "success");
      await refresh(offset);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Experiment metadata could not be updated.");
    } finally {
      setSaving(false);
    }
  };

  const removeExperiment = async () => {
    if (!deleting) return;
    setSaving(true);
    setError("");
    try {
      await axiomApi.deleteExperiment(deleting.id);
      setDeleting(null);
      onNotify("Saved plan record deleted. No run artifacts were removed.", "success");
      await refresh(experiments.length === 1 && offset > 0 ? offset - 20 : offset);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Experiment record could not be deleted.");
    } finally {
      setSaving(false);
    }
  };

  const runOfflineEvaluation = async () => {
    if (!datasetPath || !predictionField.trim() || !referenceField.trim()) return;
    setEvaluationBusy(true);
    setError("");
    try {
      const result = await axiomApi.createEvaluationRun({
        path: datasetPath,
        prediction_field: predictionField.trim(),
        reference_field: referenceField.trim(),
        split_field: splitField.trim() || undefined,
        split_value: splitValue.trim() || undefined,
        slice_field: sliceField.trim() || undefined,
        max_slices: Number(maxSlices),
        min_slice_samples: Number(minSliceSamples),
        model_label: modelLabel.trim() || undefined,
        experiment_id: evaluationExperimentId || undefined,
        baseline: markBaseline,
        baseline_run_id: baselineRunId || undefined,
        regression_metric: regressionMetric,
        regression_tolerance: Number(regressionTolerance),
      });
      onNotify(
        result.run.comparison?.status === "regression"
          ? `Regression gate failed: ${result.run.comparison.delta.toFixed(3)} ${result.run.comparison.metric}.`
          : result.run.comparison?.status === "unavailable"
            ? `Report saved, but its baseline comparison is unavailable (${result.run.comparison.reason.replaceAll("_", " ")}).`
            : "Offline evaluation report saved. No model inference was run.",
        result.run.comparison?.status === "regression" || result.run.comparison?.status === "unavailable"
          ? "warning"
          : "success",
      );
      await refreshEvaluationRuns(0);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Offline evaluation could not be completed.");
    } finally {
      setEvaluationBusy(false);
    }
  };

  const compareSavedExperiments = async () => {
    if (!comparisonBaselineExperimentId || !comparisonCandidateExperimentId) return;
    setComparisonBusy(true);
    setError("");
    setExperimentComparison(null);
    try {
      const result = await axiomApi.compareEvaluationExperiments({
        baseline_experiment_id: comparisonBaselineExperimentId,
        candidate_experiment_id: comparisonCandidateExperimentId,
        metric: comparisonMetric,
      });
      setExperimentComparison(result.comparison);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Experiment statistics could not be compared.");
    } finally {
      setComparisonBusy(false);
    }
  };

  const removeEvaluationRun = async () => {
    if (!deletingRun) return;
    setSaving(true);
    setError("");
    try {
      await axiomApi.deleteEvaluationRun(deletingRun.id);
      setDeletingRun(null);
      onNotify("Evaluation report deleted from local history.", "success");
      await refreshEvaluationRuns(evaluationRuns.length === 1 && evaluationOffset > 0 ? evaluationOffset - 20 : evaluationOffset);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Evaluation report could not be deleted.");
    } finally {
      setSaving(false);
    }
  };

  const exportEvaluationRun = (run: WorkspaceEvaluationRun) => {
    const blob = new Blob([JSON.stringify(run, null, 2)], { type: "application/json" });
    downloadBlob(blob, `axiom-evaluation-${run.id}.json`);
  };

  return <FeaturePage page="evaluation" actions={<button type="button" className="button secondary-button" onClick={() => { void refresh(); void refreshEvaluationRuns(); }} disabled={loading}><RefreshCcw size={16} /> {loading ? "Refreshing" : "Refresh history"}</button>}>
    <div className="info-grid">
      <InfoCard icon={BarChart3} label="Saved plans" value={loading ? "—" : String(total)} detail="Persistent local snapshots" tone={total ? "success" : "neutral"} />
      <InfoCard icon={Gauge} label="Offline evaluations" value={String(evaluationTotal)} detail="Scored from supplied predictions" tone={evaluationTotal ? "success" : "neutral"} />
      <InfoCard icon={TriangleAlert} label="Baselines" value={String(baselineRuns.length)} detail="Immutable local references" tone={baselineRuns.length ? "success" : "neutral"} />
    </div>
    <Surface title="Evaluate existing predictions" eyebrow="BOUNDED / LOCAL / NO INFERENCE">
      {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
      <div className="two-column-grid">
        <div>
          <label className="field"><span className="field-label-row"><span>JSONL dataset</span></span><select value={datasetPath} onChange={(event) => setDatasetPath(event.target.value)}><option value="">{datasets.length ? "Select a dataset" : "No JSONL files under data/"}</option>{datasets.map((dataset) => <option value={dataset.path} key={dataset.path}>{dataset.path} · {formatBytes(dataset.size_bytes)}</option>)}</select></label>
          <label className="field"><span className="field-label-row"><span>Prediction field</span></span><input value={predictionField} onChange={(event) => setPredictionField(event.target.value)} maxLength={160} /></label>
          <label className="field"><span className="field-label-row"><span>Reference field</span></span><input value={referenceField} onChange={(event) => setReferenceField(event.target.value)} maxLength={160} /></label>
          <label className="field"><span className="field-label-row"><span>Split field (optional)</span></span><input value={splitField} onChange={(event) => setSplitField(event.target.value)} maxLength={160} placeholder="split" /></label>
          <label className="field"><span className="field-label-row"><span>Selected split value</span></span><input value={splitValue} onChange={(event) => setSplitValue(event.target.value)} maxLength={160} placeholder="test" /></label>
          <label className="field"><span className="field-label-row"><span>Slice field (optional)</span></span><input aria-label="Evaluation slice field" value={sliceField} onChange={(event) => setSliceField(event.target.value)} maxLength={160} placeholder="cohort" /></label>
          <label className="field"><span className="field-label-row"><span>Maximum distinct slices</span></span><input aria-label="Maximum evaluation slices" type="number" min="1" max="100" step="1" value={maxSlices} onChange={(event) => setMaxSlices(event.target.value)} /></label>
          <label className="field"><span className="field-label-row"><span>Minimum samples per visible slice</span></span><input aria-label="Minimum evaluation slice samples" type="number" min="1" max="10000" step="1" value={minSliceSamples} onChange={(event) => setMinSliceSamples(event.target.value)} /><small>Groups below this threshold are hidden; default 5.</small></label>
        </div>
        <div>
          <label className="field"><span className="field-label-row"><span>Model label (optional)</span></span><input value={modelLabel} onChange={(event) => setModelLabel(event.target.value)} maxLength={256} placeholder="candidate model" /></label>
          <label className="field"><span className="field-label-row"><span>Link to saved experiment (optional)</span></span><select aria-label="Link to saved experiment" value={evaluationExperimentId} onChange={(event) => setEvaluationExperimentId(event.target.value)}><option value="">Unlinked evaluation</option>{experiments.map((experiment) => <option value={experiment.id} key={experiment.id}>{experiment.name} · {experiment.id.slice(0, 8)}</option>)}</select></label>
          <label className="field"><span className="field-label-row"><span>Compare against baseline</span></span><select value={baselineRunId} onChange={(event) => setBaselineRunId(event.target.value)}><option value="">No baseline comparison</option>{baselineRuns.map((run) => <option value={run.id} key={run.id}>{run.name} · {run.report.metrics.token_f1_micro.toFixed(3)} token F1</option>)}</select></label>
          <label className="field"><span className="field-label-row"><span>Regression metric</span></span><select value={regressionMetric} onChange={(event) => setRegressionMetric(event.target.value as typeof regressionMetric)}><option value="token_f1_micro">Token F1 (micro)</option><option value="exact_match">Exact match</option><option value="normalized_exact_match">Normalized exact match</option></select></label>
          <label className="field"><span className="field-label-row"><span>Allowed score drop</span></span><input type="number" min="0" max="1" step="0.01" value={regressionTolerance} onChange={(event) => setRegressionTolerance(event.target.value)} /></label>
          <label className="checkbox-field"><input type="checkbox" checked={markBaseline} onChange={(event) => setMarkBaseline(event.target.checked)} /><span>Mark this immutable report as a baseline</span></label>
          <p className="quiet-note">Metrics use exact match, whitespace-normalized case-insensitive exact match, and micro token F1. Optional slices report aggregate metrics by a selected categorical field; category values are hashed and never shown or stored in the report. Slice IDs are pseudonymous, not encryption or a guarantee that low-entropy values cannot be guessed.</p>
          <button type="button" className="button primary-button" onClick={() => void runOfflineEvaluation()} disabled={evaluationBusy || !datasetPath || !predictionField.trim() || !referenceField.trim() || Boolean(splitField.trim()) !== Boolean(splitValue.trim()) || (Boolean(sliceField.trim()) && (sliceField.trim() === predictionField.trim() || sliceField.trim() === referenceField.trim())) || !Number.isInteger(Number(maxSlices)) || Number(maxSlices) < 1 || Number(maxSlices) > 100 || !Number.isInteger(Number(minSliceSamples)) || Number(minSliceSamples) < 1 || Number(minSliceSamples) > 10000}>{evaluationBusy ? "Scoring bounded dataset…" : "Run offline evaluation"}</button>
        </div>
      </div>
    </Surface>
    <Surface title="Evaluation reports" eyebrow="IMMUTABLE / LOCAL HISTORY">
      {evaluationRuns.length ? <div className="module-list">{evaluationRuns.map((run) => <div className="module-row experiment-row" key={run.id}>
        <span className="module-icon"><BarChart3 size={17} /></span>
        <span className="module-copy"><b>{run.name}{run.baseline ? " · baseline" : ""}</b><small>{run.report.path} · {run.report.counts.valid_samples.toLocaleString()} samples · exact {run.report.metrics.exact_match.toFixed(3)} (95% {run.report.confidence_intervals.exact_match.low.toFixed(3)}–{run.report.confidence_intervals.exact_match.high.toFixed(3)}) · normalized {run.report.metrics.normalized_exact_match.toFixed(3)} · token F1 {run.report.metrics.token_f1_micro.toFixed(3)} · {run.status}{run.comparison ? run.comparison.status === "unavailable" ? ` · baseline comparison unavailable (${run.comparison.reason.replaceAll("_", " ")})` : ` · ${run.comparison.status} vs baseline (${run.comparison.delta >= 0 ? "+" : ""}${run.comparison.delta.toFixed(3)})` : ""}</small>{run.report.slices?.enabled && <small>Slice aggregates · {run.report.slices.groups.slice(0, 5).map((group) => `${group.id.slice(0, 19)} n=${group.samples} token F1=${group.metrics.token_f1_micro.toFixed(3)}`).join(" · ")}{run.report.slices.groups.length > 5 ? ` · +${run.report.slices.groups.length - 5} more` : ""} · {run.report.slices.suppressed_groups ?? 0} small groups suppressed · {run.report.slices.coverage ? `${(run.report.slices.coverage.reported_row_coverage * 100).toFixed(1)}% visible-row coverage` : "coverage unavailable"} · {run.report.counts.slice_overflow_rows ?? 0} rows beyond the configured group cap · category values withheld</small>}{run.provenance && <><small>Prediction provenance · job {run.provenance.prediction_job_id} · {run.provenance.dataset_path} → {run.provenance.output_path} · model {run.provenance.model_path}{run.provenance.adapter_path ? ` · adapter ${run.provenance.adapter_path}` : ""}</small><small>Fields · {run.provenance.prompt_field} → {run.provenance.prediction_field} · reference {run.provenance.reference_field}</small><small>{run.provenance.generation.device_preference}/{run.provenance.generation.precision_preference} preferred · {run.provenance.generation.max_new_tokens} tokens · temperature {run.provenance.generation.temperature.toFixed(2)} · seed {run.provenance.generation.seed ?? "unset"} · {run.provenance.prompts_truncated} clipped prompts · config only, not a reproducibility guarantee</small></>}</span>
        <StatusPill tone={run.comparison?.status === "regression" || run.comparison?.status === "unavailable" ? "warning" : run.baseline ? "success" : "neutral"}>{run.comparison?.status === "regression" ? "REGRESSION" : run.comparison?.status === "unavailable" ? "GATE UNAVAILABLE" : run.baseline ? "BASELINE" : run.status.toUpperCase()}</StatusPill>
        <button type="button" className="icon-button" aria-label={"Export " + run.name + " report as JSON"} onClick={() => exportEvaluationRun(run)}><ArrowDownToLine size={15} /></button>
        <button type="button" className="icon-button danger-icon-button" aria-label={"Delete " + run.name + " evaluation report"} onClick={() => setDeletingRun(run)}><Trash2 size={15} /></button>
      </div>)}</div> : <EmptyState icon={BarChart3} title="No evaluation reports" description="Select a local JSONL file containing precomputed prediction and reference fields. AXIOM does not run model inference here." action={<CliReference command="axiom evaluation run ./data/eval.jsonl --prediction-field prediction --reference-field reference" />} />}
      {evaluationTotal > 20 && <div className="pagination-actions"><button type="button" className="button secondary-button" disabled={evaluationOffset === 0} onClick={() => void refreshEvaluationRuns(Math.max(0, evaluationOffset - 20))}>Previous</button><small>{evaluationOffset + 1}–{Math.min(evaluationOffset + evaluationRuns.length, evaluationTotal)} of {evaluationTotal}</small><button type="button" className="button secondary-button" disabled={evaluationOffset + evaluationRuns.length >= evaluationTotal} onClick={() => void refreshEvaluationRuns(evaluationOffset + 20)}>Next</button></div>}
    </Surface>
    <Surface title="Repeated experiment comparison" eyebrow="CORPUS-MATCHED STATISTICS">
      <p className="quiet-note">Link offline evaluation reports to saved experiment snapshots, then compare repeated scores on the same fully fingerprinted reference corpus. A p-value is shown only when both groups have at least two complete replicates and the observed variance supports a defined Welch statistic.</p>
      <div className="two-column-grid">
        <label className="field">
          <span className="field-label-row"><span>Baseline experiment</span></span>
          <select aria-label="Baseline experiment" value={comparisonBaselineExperimentId} onChange={(event) => setComparisonBaselineExperimentId(event.target.value)}>
            <option value="">Choose baseline experiment</option>
            {experiments.map((experiment) => <option key={experiment.id} value={experiment.id}>{experiment.name} · {experiment.id.slice(0, 8)}</option>)}
          </select>
        </label>
        <label className="field">
          <span className="field-label-row"><span>Candidate experiment</span></span>
          <select aria-label="Candidate experiment" value={comparisonCandidateExperimentId} onChange={(event) => setComparisonCandidateExperimentId(event.target.value)}>
            <option value="">Choose candidate experiment</option>
            {experiments.map((experiment) => <option key={experiment.id} value={experiment.id}>{experiment.name} · {experiment.id.slice(0, 8)}</option>)}
          </select>
        </label>
        <label className="field">
          <span className="field-label-row"><span>Metric</span></span>
          <select aria-label="Comparison metric" value={comparisonMetric} onChange={(event) => setComparisonMetric(event.target.value as typeof comparisonMetric)}>
            <option value="token_f1_micro">Token F1 (micro)</option>
            <option value="exact_match">Exact match</option>
            <option value="normalized_exact_match">Normalized exact match</option>
          </select>
        </label>
      </div>
      <button type="button" className="button primary-button" onClick={() => void compareSavedExperiments()} disabled={comparisonBusy || !comparisonBaselineExperimentId || !comparisonCandidateExperimentId || comparisonBaselineExperimentId === comparisonCandidateExperimentId}>
        {comparisonBusy ? "Comparing replicates…" : "Compare saved experiments"}
      </button>
      {experimentComparison && <div className="comparison-report" role="status">
        <StatusPill tone={experimentComparison.difference.direction === "regressed" ? "warning" : "success"}>{experimentComparison.difference.direction.toUpperCase()}</StatusPill>
        <h3>{experimentComparison.metric.replaceAll("_", " ")}</h3>
        <div className="two-column-grid">
          <div><b>{experimentComparison.baseline.experiment_name}</b><p>{experimentComparison.baseline.replicate_count} complete replicates · mean {experimentComparison.baseline.mean.toFixed(4)} · SD {experimentComparison.baseline.sample_standard_deviation === null ? "n/a" : experimentComparison.baseline.sample_standard_deviation.toFixed(4)}</p></div>
          <div><b>{experimentComparison.candidate.experiment_name}</b><p>{experimentComparison.candidate.replicate_count} complete replicates · mean {experimentComparison.candidate.mean.toFixed(4)} · SD {experimentComparison.candidate.sample_standard_deviation === null ? "n/a" : experimentComparison.candidate.sample_standard_deviation.toFixed(4)}</p></div>
        </div>
        <p>Candidate − baseline: <b>{(experimentComparison.difference.candidate_minus_baseline_mean >= 0 ? "+" : "") + experimentComparison.difference.candidate_minus_baseline_mean.toFixed(5)}</b></p>
        <p>{experimentComparison.statistical_test.status === "degenerate_zero_variance" ? "Welch test undefined: " + (experimentComparison.statistical_test.note ?? "Both groups have zero within-group variance; an inferential p-value is undefined.") : experimentComparison.statistical_test.p_value === null ? "Welch test unavailable: at least two complete replicates per experiment are required." : "Welch two-sided p = " + experimentComparison.statistical_test.p_value.toFixed(6) + " · t = " + (experimentComparison.statistical_test.t_statistic === null ? "n/a" : experimentComparison.statistical_test.t_statistic.toFixed(4)) + " · df = " + (experimentComparison.statistical_test.degrees_of_freedom === null ? "n/a" : experimentComparison.statistical_test.degrees_of_freedom.toFixed(2))}</p>
        <p className="quiet-note">Corpus SHA-256 {experimentComparison.corpus.comparison_corpus_sha256.slice(0, 16)}… · {experimentComparison.corpus.sample_count.toLocaleString()} samples</p>
        <p className="quiet-note">{experimentComparison.scope_note}</p>
      </div>}
    </Surface>
    <Surface title="Experiment history" eyebrow="PERSISTENT / LOCAL">
      {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
      <div className="experiment-filters">
        <label className="event-filter"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search name, model, dataset, notes, or tags" aria-label="Search experiments" /></label>
        <label className="event-filter"><Tag size={15} /><input value={tagFilter} onChange={(event) => setTagFilter(event.target.value)} placeholder="Filter by exact tag" aria-label="Filter experiments by tag" /></label>
      </div>
      {loading ? <div className="loading-state" role="status">Loading saved experiments…</div> : experiments.length ? <div className="module-list">{experiments.map((experiment) => <div className="module-row experiment-row" key={experiment.id}>
        <span className="module-icon"><CircleGauge size={17} /></span>
        <span className="module-copy"><b>{experiment.name}</b><small>{experiment.parameter_billions}B parameters · requested {experiment.requested_method} · estimate {experiment.plan.method}/{experiment.plan.precision} · {experiment.hardware?.gpu_name || "CPU"} · {formatTimestamp(experiment.created_at)}{experiment.tags.length ? " · tags: " + experiment.tags.join(", ") : ""}</small></span>
        <StatusPill tone="neutral">PLANNED</StatusPill>
        <button type="button" className="icon-button" aria-label={"Edit " + experiment.name + " metadata"} onClick={() => beginEdit(experiment)}><Pencil size={15} /></button>
        <button type="button" className="icon-button danger-icon-button" aria-label={"Delete " + experiment.name + " plan"} onClick={() => setDeleting(experiment)}><Trash2 size={15} /></button>
      </div>)}</div> : <EmptyState icon={CircleGauge} title="No saved experiments" description="Build a hardware-aware plan in Training, then save it here. Saved records describe plans only; they do not represent completed runs." action={<CliReference command="axiom experiment list" />} />}
      {total > 20 && <div className="pagination-actions"><button type="button" className="button secondary-button" disabled={offset === 0 || loading} onClick={() => void refresh(Math.max(0, offset - 20))}>Previous</button><small>{offset + 1}–{Math.min(offset + experiments.length, total)} of {total}</small><button type="button" className="button secondary-button" disabled={offset + experiments.length >= total || loading} onClick={() => void refresh(offset + 20)}>Next</button></div>}
    </Surface>
    <Callout tone="info" title="Precomputed outputs only">Evaluation scores compare existing reference and prediction text. AXIOM does not execute a model, and these text metrics are not a substitute for task-specific human review. Prediction-job provenance records paths and generation settings so you can identify the run later; it cannot guarantee exact reproduction if model files, runtime versions, or hardware change.</Callout>
    {editing && <div className="dialog-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !saving) setEditing(null); }}><section className="dialog" role="dialog" aria-modal="true" aria-labelledby="edit-experiment-title"><div className="dialog-head"><div><p className="eyebrow">METADATA ONLY</p><h2 id="edit-experiment-title">Edit {editing.name}</h2></div><button type="button" className="icon-button" aria-label="Close edit dialog" onClick={() => setEditing(null)} disabled={saving}><X size={16} /></button></div><p className="quiet-note">Editing does not change the saved hardware-aware plan snapshot.</p><label className="field"><span className="field-label-row"><span>Name</span></span><input value={editName} onChange={(event) => setEditName(event.target.value)} maxLength={120} /></label><label className="field"><span className="field-label-row"><span>Notes</span></span><textarea value={editNotes} onChange={(event) => setEditNotes(event.target.value)} maxLength={1000} rows={3} /></label><label className="field"><span className="field-label-row"><span>Tags, comma separated</span></span><input value={editTags} onChange={(event) => setEditTags(event.target.value)} maxLength={1400} placeholder="baseline, review" /></label><div className="integration-form-actions"><button type="button" className="button secondary-button" onClick={() => setEditing(null)} disabled={saving}>Cancel</button><button type="button" className="button primary-button" onClick={() => void saveMetadata()} disabled={saving || !editName.trim()}>{saving ? "Saving…" : "Save metadata"}</button></div></section></div>}
    {deleting && <ConfirmationDialog titleId="delete-experiment-title" descriptionId="delete-experiment-description" eyebrow="CONFIRM DELETION" title={`Delete ${deleting.name}?`} description="This removes the saved plan record only. No model, dataset, or run artifacts are deleted." confirmLabel="Delete plan record" busyLabel="Deleting…" busy={saving} onCancel={() => setDeleting(null)} onConfirm={() => void removeExperiment()} />}
    {deletingRun && <ConfirmationDialog titleId="delete-evaluation-title" descriptionId="delete-evaluation-description" eyebrow="CONFIRM DELETION" title={`Delete ${deletingRun.name}?`} description="This removes only the saved aggregate report. The source dataset is unchanged." confirmLabel="Delete report" busyLabel="Deleting…" busy={saving} onCancel={() => setDeletingRun(null)} onConfirm={() => void removeEvaluationRun()} />}
  </FeaturePage>;
}

const workflowNodeLabels: Record<WorkflowNodeType, string> = {
  "dataset.profile": "Profile dataset",
  "model.inspect": "Inspect model",
  "training.plan": "Create training plan",
  "evaluation.run": "Evaluation step",
  "report.export": "Export report",
};

const workflowNodePortSchemas: Record<WorkflowNodeType, WorkflowNodePortSchema> = {
  "dataset.profile": {
    inputs: [{ id: "artifact", data_type: "artifact", required: false }],
    outputs: [
      { id: "dataset", data_type: "dataset", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    required_any_inputs: [],
  },
  "model.inspect": {
    inputs: [{ id: "artifact", data_type: "artifact", required: false }],
    outputs: [
      { id: "model", data_type: "model", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    required_any_inputs: [],
  },
  "training.plan": {
    inputs: [
      { id: "dataset", data_type: "dataset", required: true },
      { id: "model", data_type: "model", required: true },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    outputs: [
      { id: "plan", data_type: "plan", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    required_any_inputs: [],
  },
  "evaluation.run": {
    inputs: [
      { id: "plan", data_type: "plan", required: true },
      { id: "dataset", data_type: "dataset", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    outputs: [
      { id: "evaluation", data_type: "evaluation", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    required_any_inputs: [],
  },
  "report.export": {
    inputs: [
      { id: "dataset", data_type: "dataset", required: false },
      { id: "plan", data_type: "plan", required: false },
      { id: "evaluation", data_type: "evaluation", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    outputs: [
      { id: "report", data_type: "report", required: false },
      { id: "artifact", data_type: "artifact", required: false },
    ],
    required_any_inputs: ["dataset", "plan", "evaluation"],
  },
};

function getWorkflowNodePorts(node: WorkflowNode): WorkflowNodePortSchema {
  return node.ports ?? workflowNodePortSchemas[node.type];
}

function createWorkflowEdge(
  source: WorkflowNode,
  target: WorkflowNode,
  allowGenericArtifact = false,
): WorkflowEdge | null {
  const sourcePorts = getWorkflowNodePorts(source).outputs;
  const targetPorts = getWorkflowNodePorts(target).inputs;
  const candidates = sourcePorts.flatMap((sourcePort) =>
    targetPorts
      .filter((targetPort) => targetPort.data_type === sourcePort.data_type)
      .map((targetPort) => ({ sourcePort, targetPort })),
  );
  const selected = candidates.find((candidate) => candidate.sourcePort.data_type !== "artifact")
    ?? (allowGenericArtifact ? candidates.find((candidate) => candidate.sourcePort.data_type === "artifact") : undefined);
  return selected ? {
    source: source.id,
    target: target.id,
    source_port: selected.sourcePort.id,
    target_port: selected.targetPort.id,
  } : null;
}

function Workflows({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [workflows, setWorkflows] = useState<WorkspaceWorkflow[]>([]);
  const [workflowTotal, setWorkflowTotal] = useState(0);
  const [workflowCursor, setWorkflowCursor] = useState<string | null>(null);
  const [workflowHasMore, setWorkflowHasMore] = useState(false);
  const [workflowLoadingMore, setWorkflowLoadingMore] = useState(false);
  const [workflowSearchInput, setWorkflowSearchInput] = useState("");
  const [workflowSearch, setWorkflowSearch] = useState("");
  const [templates, setTemplates] = useState<WorkflowTemplate[]>([]);
  const [workflowId, setWorkflowId] = useState<string | null>(null);
  const [templateId, setTemplateId] = useState("");
  const [name, setName] = useState("New local workflow");
  const [nodes, setNodes] = useState<WorkflowNode[]>([]);
  const [edges, setEdges] = useState<WorkflowEdge[]>([]);
  const [nodeType, setNodeType] = useState<WorkflowNodeType>("dataset.profile");
  const [connectionSourceId, setConnectionSourceId] = useState("");
  const [connectionTargetId, setConnectionTargetId] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [validation, setValidation] = useState("");
  const [validationWarnings, setValidationWarnings] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [dryRun, setDryRun] = useState<WorkflowDryRun | null>(null);
  const [dryRunBusy, setDryRunBusy] = useState(false);
  const [dryRunParameters, setDryRunParameters] = useState("7");
  const [dryRunMethod, setDryRunMethod] = useState("auto");
  const [dryRunSeed, setDryRunSeed] = useState("42");
  const [autosaveEnabled, setAutosaveEnabled] = useState(true);
  const [workspaceCatalog, setWorkspaceCatalog] = useState<WorkspaceCatalog | null>(null);
  const [deployTargetId, setDeployTargetId] = useState("");
  const [deploymentBusy, setDeploymentBusy] = useState(false);
  const [deploymentError, setDeploymentError] = useState("");
  const selectedWorkflow = workflows.find((workflow) => workflow.id === workflowId);
  const deploymentTargets = workspaceCatalog?.workspaces.filter(
    (workspace) => workspace.id !== workspaceCatalog.active_workspace_id && workspace.status === "ready",
  ) ?? [];
  const workflowDirty = Boolean(selectedWorkflow && (
    name !== selectedWorkflow.name
    || JSON.stringify(nodes) !== JSON.stringify(selectedWorkflow.nodes)
    || JSON.stringify(edges) !== JSON.stringify(selectedWorkflow.edges)
  ));

  const refresh = async (search = workflowSearchInput.trim()) => {
    setLoading(true);
    setWorkflowLoadingMore(false);
    setError("");
    try {
      const [page, availableTemplates] = await Promise.all([
        axiomApi.workflowsPage({ limit: 20, q: search }),
        axiomApi.workflowTemplates(),
      ]);
      setWorkflows(page.workflows);
      setWorkflowTotal(page.total);
      setWorkflowCursor(page.next_cursor);
      setWorkflowHasMore(page.has_more);
      setWorkflowSearch(search);
      setTemplates(availableTemplates);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow list unavailable.");
    } finally {
      setLoading(false);
    }
  };

  const loadMoreWorkflows = async () => {
    if (!workflowHasMore || !workflowCursor || loading || workflowLoadingMore) return;
    setWorkflowLoadingMore(true);
    setError("");
    try {
      const page = await axiomApi.workflowsPage({
        limit: 20,
        after_workflow_id: workflowCursor,
        q: workflowSearch,
      });
      setWorkflows((current) => [...current, ...page.workflows]);
      setWorkflowTotal(page.total);
      setWorkflowCursor(page.next_cursor);
      setWorkflowHasMore(page.has_more);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "More workflow designs could not be loaded.");
    } finally {
      setWorkflowLoadingMore(false);
    }
  };

  useEffect(() => { void refresh(); }, []);

  useEffect(() => {
    let active = true;
    void axiomApi.workspaces().then((catalog) => {
      if (!active) return;
      setWorkspaceCatalog(catalog);
      setDeployTargetId(catalog.workspaces.find(
        (workspace) => workspace.id !== catalog.active_workspace_id && workspace.status === "ready",
      )?.id ?? "");
    }).catch((cause: unknown) => {
      if (active) setDeploymentError(cause instanceof Error ? cause.message : "Workspace list unavailable.");
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!autosaveEnabled || !workflowId || !workflowDirty || saving) return;
    const timeout = window.setTimeout(() => {
      setSaving(true);
      setError("");
      void axiomApi.updateWorkflow(workflowId, { name, nodes, edges })
        .then(({ workflow }) => {
          setWorkflows((current) => current.map((item) => item.id === workflow.id ? workflow : item));
          setValidation(`Autosaved · revision ${workflow.revision} · design only`);
          setDryRun(null);
        })
        .catch((cause: unknown) => {
          setError(cause instanceof Error ? cause.message : "Workflow autosave failed.");
          setAutosaveEnabled(false);
        })
        .finally(() => setSaving(false));
    }, 900);
    return () => window.clearTimeout(timeout);
  }, [autosaveEnabled, workflowId, workflowDirty, saving, name, nodes, edges]);

  const startNew = () => {
    setWorkflowId(null);
    setName("New local workflow");
    setNodes([]);
    setEdges([]);
    setConnectionSourceId("");
    setConnectionTargetId("");
    setValidation("");
    setValidationWarnings([]);
    setError("");
    setDryRun(null);
  };

  const selectWorkflow = (id: string) => {
    const selected = workflows.find((item) => item.id === id);
    if (!selected) return;
    setWorkflowId(selected.id);
    setName(selected.name);
    setNodes(selected.nodes);
    setEdges(selected.edges);
    setConnectionSourceId(selected.nodes[0]?.id ?? "");
    setConnectionTargetId(selected.nodes.at(-1)?.id ?? "");
    setValidation("");
    setValidationWarnings([]);
    setError("");
    setDryRun(null);
  };

  const loadTemplate = () => {
    const template = templates.find((item) => item.id === templateId);
    if (!template) return;
    setWorkflowId(null);
    setName(template.name);
    setNodes(template.nodes.map((node) => ({ ...node, ports: node.ports ?? workflowNodePortSchemas[node.type] })));
    setEdges(template.edges.map((edge) => ({ ...edge })));
    setConnectionSourceId(template.nodes[0]?.id ?? "");
    setConnectionTargetId(template.nodes.at(-1)?.id ?? "");
    setValidation("");
    setValidationWarnings([]);
    setError("");
    setDryRun(null);
  };

  const duplicateWorkflow = async () => {
    if (!workflowId) return;
    setSaving(true);
    setError("");
    try {
      const result = await axiomApi.duplicateWorkflow(workflowId);
      setWorkflowId(result.workflow.id);
      setName(result.workflow.name);
      setNodes(result.workflow.nodes);
      setEdges(result.workflow.edges);
      setConnectionSourceId(result.workflow.nodes[0]?.id ?? "");
      setConnectionTargetId(result.workflow.nodes.at(-1)?.id ?? "");
      setValidation("Copied as a new revision-1 design");
      setValidationWarnings([]);
      setDryRun(null);
      onNotify("Workflow duplicated locally.", "success");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow could not be duplicated.");
    } finally {
      setSaving(false);
    }
  };

  const addNode = () => {
    if (nodes.length >= 64) return;
    const id = `step-${crypto.randomUUID()}`;
    const node: WorkflowNode = { id, type: nodeType, ports: workflowNodePortSchemas[nodeType] };
    const occupiedInputs = new Set<string>();
    const autoConnections = nodes.flatMap((existing) => {
      const edge = createWorkflowEdge(existing, node);
      if (!edge || occupiedInputs.has(edge.target_port ?? "")) return [];
      occupiedInputs.add(edge.target_port ?? "");
      return [edge];
    });
    setNodes((current) => [...current, node]);
    setEdges((current) => [...current, ...autoConnections]);
    setConnectionSourceId((current) => current || nodes[0]?.id || id);
    setConnectionTargetId(id);
    setValidation("");
    setValidationWarnings([]);
    setDryRun(null);
  };

  const addConnection = () => {
    const source = nodes.find((node) => node.id === connectionSourceId);
    const target = nodes.find((node) => node.id === connectionTargetId);
    if (!source || !target) {
      setError("Choose an existing source step and target step.");
      return;
    }
    if (source.id === target.id) {
      setError("A workflow step cannot connect to itself.");
      return;
    }
    const edge = createWorkflowEdge(source, target, true);
    if (!edge) {
      setError("These steps do not expose compatible output and input ports.");
      return;
    }
    if (edges.some((existing) =>
      existing.source === edge.source
      && existing.target === edge.target
      && existing.source_port === edge.source_port
      && existing.target_port === edge.target_port
    )) {
      setError("That port connection already exists.");
      return;
    }
    if (edges.some((existing) => existing.target === edge.target && existing.target_port === edge.target_port)) {
      setError(`Input ${edge.target_port} already has a connection.`);
      return;
    }
    setEdges((current) => [...current, edge]);
    setError("");
    setValidation("");
    setValidationWarnings([]);
    setDryRun(null);
  };

  const removeConnection = (edge: WorkflowEdge) => {
    setEdges((current) => current.filter((existing) => !(
      existing.source === edge.source
      && existing.target === edge.target
      && existing.source_port === edge.source_port
      && existing.target_port === edge.target_port
    )));
    setValidation("");
    setValidationWarnings([]);
    setDryRun(null);
  };

  const removeNode = (id: string) => {
    const remaining = nodes.filter((node) => node.id !== id);
    setNodes(remaining);
    setEdges((current) => current.filter((edge) => edge.source !== id && edge.target !== id));
    if (connectionSourceId === id) setConnectionSourceId(remaining[0]?.id ?? "");
    if (connectionTargetId === id) setConnectionTargetId(remaining.at(-1)?.id ?? "");
    setValidation("");
    setValidationWarnings([]);
    setDryRun(null);
  };

  const runDryRun = async () => {
    if (!workflowId || workflowDirty) return;
    const parameters = Number(dryRunParameters);
    if (!Number.isFinite(parameters) || parameters <= 0 || parameters > 1000) {
      onNotify("Model size must be between 0 and 1000 billion parameters.", "warning");
      return;
    }
    const seed = Number(dryRunSeed);
    if (!Number.isInteger(seed) || seed < 0 || seed > 4_294_967_295) {
      onNotify("Seed must be an integer between 0 and 4,294,967,295.", "warning");
      return;
    }
    setDryRunBusy(true);
    setError("");
    try {
      const result = await axiomApi.dryRunWorkflow(workflowId, {
        parameter_billions: parameters,
        method: dryRunMethod,
        seed,
      });
      setDryRun(result.dry_run);
      onNotify("Workflow dry run completed. No job was created or executed.", "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow dry run failed.");
    } finally {
      setDryRunBusy(false);
    }
  };

  const validateGraph = async () => {
    setError("");
    setValidation("");
    try {
      const result = await axiomApi.validateWorkflow({ name, nodes, edges });
      const warnings = (result.missing_inputs ?? []).map((item) => `${item.node_id} · ${item.port_id}: ${item.reason}`);
      setValidation(`${result.node_count} steps · ${result.connection_count} connections · no cycles${warnings.length ? ` · ${warnings.length} input warning(s)` : " · required inputs connected"}`);
      setValidationWarnings(warnings);
      return true;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow validation failed.");
      setValidationWarnings([]);
      return false;
    }
  };

  const saveWorkflow = async () => {
    setSaving(true);
    const valid = await validateGraph();
    if (!valid) {
      setSaving(false);
      return;
    }
    try {
      const payload = { name, nodes, edges };
      const result = workflowId
        ? await axiomApi.updateWorkflow(workflowId, payload)
        : await axiomApi.createWorkflow(payload);
      setWorkflowId(result.workflow.id);
      setDryRun(null);
      setValidation("Saved · design only · execution is disabled");
      onNotify("Workflow saved. It is validated but cannot execute yet.", "success");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow could not be saved.");
    } finally {
      setSaving(false);
    }
  };

  const exportReproducibilityManifest = () => {
    if (!dryRun) return;
    const blob = new Blob([JSON.stringify(dryRun.reproducibility_manifest, null, 2)], { type: "application/json" });
    downloadBlob(blob, `workflow-${dryRun.workflow_id}-reproducibility.json`);
  };

  const deployWorkflow = async () => {
    if (!workflowId || workflowDirty || !deployTargetId || deploymentBusy) return;
    setDeploymentBusy(true);
    setDeploymentError("");
    try {
      const result = await axiomApi.deployWorkflow(workflowId, deployTargetId);
      onNotify(
        `Published a separate copy of “${result.workflow.name}” to ${result.deployment.target_workspace_name}. No workflow job was executed.`,
        "success",
      );
    } catch (cause) {
      setDeploymentError(cause instanceof Error ? cause.message : "Workflow could not be published.");
    } finally {
      setDeploymentBusy(false);
    }
  };

  return <FeaturePage page="workflows" actions={<><button type="button" className="button secondary-button" onClick={() => void duplicateWorkflow()} disabled={!workflowId || saving}><Copy size={15} /> Duplicate selected</button><button type="button" className="button secondary-button" onClick={startNew}><Plus size={16} /> New workflow</button></>}>
    <div className="info-grid">
      <InfoCard icon={GitBranch} label="Saved graphs" value={loading ? "—" : String(workflows.length)} detail="Persistent local workflows" tone={workflows.length ? "success" : "neutral"} />
      <InfoCard icon={CircleCheck} label="Validation" value={validation ? "Passed" : "On demand"} detail={validation || "Backend checks graph structure"} tone={validation ? "success" : "neutral"} />
      <InfoCard icon={TriangleAlert} label="Execution" value="Disabled" detail="No training runner is attached" tone="warning" />
    </div>
    <Surface title="Workspace deployment" eyebrow="PUBLISH A WORKFLOW DESIGN" action={<StatusPill tone="neutral">COPY ONLY</StatusPill>}>
      <div className="workflow-deploy-row">
        <div className="workflow-deploy-copy">
          <b>Publish to another workspace</b>
          <small>Copy the saved graph into a workspace with its own model registry, native model storage, datasets and workflow history. A running Ollama daemon remains shared. Publishing does not run training or evaluation.</small>
        </div>
        <label className="field workflow-deploy-target">
          <span className="field-label-row"><span>Target workspace</span></span>
          <select value={deployTargetId} onChange={(event) => setDeployTargetId(event.target.value)} disabled={!deploymentTargets.length}>
            <option value="">{deploymentTargets.length ? "Choose a workspace" : "Create another workspace first"}</option>
            {deploymentTargets.map((workspace) => <option key={workspace.id} value={workspace.id}>{workspace.name}</option>)}
          </select>
        </label>
        <button type="button" className="button primary-button" onClick={() => void deployWorkflow()} disabled={!workflowId || workflowDirty || !deployTargetId || deploymentBusy}>
          {deploymentBusy ? "Publishing…" : "Publish workflow copy"}
        </button>
      </div>
      {workflowDirty && workflowId && <p className="quiet-note">Save your unsaved graph changes before publishing.</p>}
      {deploymentError && <InlineAlert tone="warning" role="alert">{deploymentError}</InlineAlert>}
      {selectedWorkflow?.deployment && <div className="dataset-quality-check passed"><b>Published copy</b><small>Source: {selectedWorkflow.deployment.source_workspace_name} · published {formatTimestamp(selectedWorkflow.deployment.deployed_at)} · this design remains non-executable.</small></div>}
    </Surface>
    <div className="two-column-grid workflow-layout">
      <Surface title="Workflow graph" eyebrow="DESIGN / VALIDATE / SAVE" action={<StatusPill tone="neutral">NOT EXECUTABLE</StatusPill>}>
        <div className="workflow-template-row">
          <label className="field"><span className="field-label-row"><span>Start from template</span></span><select value={templateId} onChange={(event) => setTemplateId(event.target.value)}><option value="">Choose a template</option>{templates.map((template) => <option key={template.id} value={template.id}>{template.name}</option>)}</select></label>
          <button type="button" className="button secondary-button" onClick={loadTemplate} disabled={!templateId}><FileCode2 size={15} /> Load template</button>
        </div>
        {templateId && <p className="quiet-note">{templates.find((template) => template.id === templateId)?.description}</p>}
        <label className="field"><span className="field-label-row"><span>Workflow name</span></span><input value={name} maxLength={120} onChange={(event) => { setName(event.target.value); setValidation(""); setValidationWarnings([]); setDryRun(null); }} /></label>
        <div className="workflow-builder-controls">
          <label className="field"><span className="field-label-row"><span>Add step</span></span><select value={nodeType} onChange={(event) => setNodeType(event.target.value as WorkflowNodeType)}>{Object.entries(workflowNodeLabels).map(([type, label]) => <option key={type} value={type}>{label}</option>)}</select></label>
          <button type="button" className="button secondary-button" onClick={addNode} disabled={nodes.length >= 64}><Plus size={15} /> {nodes.length >= 64 ? "Step limit reached" : "Add step"}</button>
        </div>
        <div className="workflow-dry-run-controls">
          <label className="field"><span className="field-label-row"><span>Estimate model size (billions)</span></span><input inputMode="decimal" value={dryRunParameters} onChange={(event) => { setDryRunParameters(event.target.value); setDryRun(null); }} maxLength={8} /></label>
          <label className="field"><span className="field-label-row"><span>Planning method</span></span><select value={dryRunMethod} onChange={(event) => { setDryRunMethod(event.target.value); setDryRun(null); }}><option value="auto">Auto</option><option value="qlora">QLoRA</option><option value="lora">LoRA</option><option value="full">Full fine-tune</option></select></label>
          <label className="field"><span className="field-label-row"><span>Planned seed</span></span><input inputMode="numeric" value={dryRunSeed} onChange={(event) => { setDryRunSeed(event.target.value); setDryRun(null); }} maxLength={10} /></label>
        </div>
        <label className="workflow-autosave-toggle"><input type="checkbox" checked={autosaveEnabled} onChange={(event) => setAutosaveEnabled(event.target.checked)} /><span><b>Autosave selected workflow</b><small>Existing saved designs update locally 900 ms after an edit; new workflows still require Save workflow.</small></span></label>
        {nodes.length ? <>
          <div className="workflow-canvas" aria-label="Workflow graph nodes">
            {nodes.map((node, index) => {
              const ports = getWorkflowNodePorts(node);
              return <div className="workflow-node" key={node.id}>
                <div className="workflow-node-heading">
                  <span className="workflow-node-number">{String(index + 1).padStart(2, "0")}</span>
                  <b>{workflowNodeLabels[node.type]}</b>
                  <button type="button" className="workflow-node-remove" onClick={() => removeNode(node.id)} aria-label={`Remove ${workflowNodeLabels[node.type]} step`}><X size={13} /></button>
                </div>
                <small className="workflow-node-id">{node.id} · {node.type}</small>
                <div className="workflow-port-columns">
                  <div><span className="workflow-port-heading">INPUTS</span>{ports.inputs.map((port) => <span className={`workflow-port ${port.required ? "required" : ""}`} key={port.id}>{port.id} · {port.data_type}{port.required ? " · required" : ""}</span>)}</div>
                  <div><span className="workflow-port-heading">OUTPUTS</span>{ports.outputs.map((port) => <span className="workflow-port" key={port.id}>{port.id} · {port.data_type}</span>)}</div>
                </div>
              </div>;
            })}
          </div>
          <div className="workflow-connection-controls">
            <label className="field"><span className="field-label-row"><span>From step</span></span>
              <select aria-label="Connection source" value={connectionSourceId} onChange={(event) => setConnectionSourceId(event.target.value)}>
                <option value="">Choose source</option>
                {nodes.map((node) => <option key={node.id} value={node.id}>{workflowNodeLabels[node.type]} · {node.id.slice(0, 8)}</option>)}
              </select>
            </label>
            <label className="field"><span className="field-label-row"><span>To step</span></span>
              <select aria-label="Connection target" value={connectionTargetId} onChange={(event) => setConnectionTargetId(event.target.value)}>
                <option value="">Choose target</option>
                {nodes.map((node) => <option key={node.id} value={node.id}>{workflowNodeLabels[node.type]} · {node.id.slice(0, 8)}</option>)}
              </select>
            </label>
            <button type="button" className="button secondary-button" onClick={addConnection} disabled={nodes.length < 2 || saving}><GitBranch size={15} /> Add connection</button>
          </div>
          <div className="workflow-edge-list" aria-label="Workflow connections">
            <div className="workflow-edge-list-heading">CONNECTIONS · {edges.length}</div>
            {edges.length ? edges.map((edge, index) => {
              const source = nodes.find((node) => node.id === edge.source);
              const target = nodes.find((node) => node.id === edge.target);
              return <div className="workflow-edge-row" key={`${edge.source}:${edge.source_port}:${edge.target}:${edge.target_port}:${index}`}>
                <span><b>{source ? workflowNodeLabels[source.type] : edge.source}</b><small>{edge.source_port ?? "legacy output"}</small></span>
                <ArrowRight size={15} aria-hidden="true" />
                <span><b>{target ? workflowNodeLabels[target.type] : edge.target}</b><small>{edge.target_port ?? "legacy input"}</small></span>
                <button type="button" className="workflow-node-remove" onClick={() => removeConnection(edge)} aria-label={`Remove connection from ${edge.source} to ${edge.target}`}><X size={13} /></button>
              </div>;
            }) : <p className="quiet-note">No connections yet. Add a compatible edge between two steps.</p>}
          </div>
        </> : <EmptyState icon={GitBranch} title="Start with a workflow step" description="Add typed steps, then connect their compatible ports. The backend validates port types, required inputs, duplicate links and cycles." />}
        {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
        {validation && <InlineAlert tone={validationWarnings.length ? "warning" : "success"}>{validation}{validationWarnings.length > 0 && <ul>{validationWarnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}</InlineAlert>}
        <div className="integration-form-actions">
          <button type="button" className="button secondary-button" onClick={() => void runDryRun()} disabled={!workflowId || workflowDirty || saving || dryRunBusy}>{dryRunBusy ? "Estimating…" : workflowDirty ? "Save to dry-run changes" : "Dry-run saved graph"}</button>
          <button type="button" className="button secondary-button" onClick={() => void validateGraph()} disabled={saving}>Validate graph</button>
          <button type="button" className="button primary-button" onClick={() => void saveWorkflow()} disabled={saving}>{saving ? "Saving…" : workflowId ? "Save changes" : "Save workflow"}</button>
        </div>
      </Surface>
      <Surface title="Saved workflows" eyebrow="LOCAL WORKSPACE">
        <div className="event-filter"><Search size={15} /><input aria-label="Search saved workflows" placeholder="Search by workflow name, ID, or node type" value={workflowSearchInput} onChange={(event) => setWorkflowSearchInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void refresh(workflowSearchInput.trim()); }} /><button type="button" className="button secondary-button" onClick={() => void refresh(workflowSearchInput.trim())} disabled={loading}>Search</button></div>
        {loading ? <div className="loading-state" role="status">Loading workflows…</div> : error && !workflows.length ? <InlineAlert tone="warning" role="alert">{error}</InlineAlert> : workflows.length ? <div className="module-list">{workflows.map((workflow) => <button type="button" className={`module-row workflow-list-item ${workflow.id === workflowId ? "selected" : ""}`} key={workflow.id} onClick={() => selectWorkflow(workflow.id)}><span className="module-icon"><GitBranch size={17} /></span><span className="module-copy"><b>{workflow.name}</b><small>{workflow.nodes.length} steps · revision {workflow.revision} · updated {formatTimestamp(workflow.updated_at)}</small></span><StatusPill tone="neutral">DESIGN</StatusPill></button>)}</div> : <EmptyState icon={GitBranch} title="No saved workflows" description={workflowSearch ? "No saved workflow designs match this search." : "Create and validate a workflow graph; saved graphs are local JSON metadata."} />}
        {!loading && <div className="pagination-actions"><small>Showing {workflows.length} of {workflowTotal} workflow designs</small>{workflowHasMore && <button type="button" className="button secondary-button" onClick={() => void loadMoreWorkflows()} disabled={workflowLoadingMore}>{workflowLoadingMore ? "Loading…" : "Load more workflows"}</button>}</div>}
        {selectedWorkflow && <details className="workflow-history"><summary>Revision history · {selectedWorkflow.versions.length} saved versions</summary><div className="workflow-version-list"><div><b>Current · r{selectedWorkflow.revision}</b><small>{selectedWorkflow.name} · {formatTimestamp(selectedWorkflow.updated_at)}</small></div>{[...selectedWorkflow.versions].reverse().map((version) => <div key={version.revision}><b>Revision {version.revision}</b><small>{version.name} · {formatTimestamp(version.updated_at)} · {version.nodes.length} steps</small></div>)}</div></details>}
      </Surface>
    </div>
    {dryRun && <Surface title="Workflow dry-run summary" eyebrow={`PLANNING ONLY · REVISION ${dryRun.workflow_revision}`} action={<div className="dataset-page-actions"><button type="button" className="button secondary-button" onClick={exportReproducibilityManifest}><ArrowDownToLine size={15} /> Export manifest</button><StatusPill tone="warning">NOT EXECUTED</StatusPill></div>}>
      <p className="quiet-note">No training, evaluation, or report job was created. This summary uses current hardware detection and the requested planning settings.</p>
      <div className="info-grid">
        <InfoCard icon={Gauge} label="Estimated VRAM" value={dryRun.resource_summary.estimated_vram_gb === null ? "Not needed" : `${dryRun.resource_summary.estimated_vram_gb.toFixed(1)} GB`} detail={dryRun.resource_summary.method || "No training-plan node"} tone="neutral" />
        <InfoCard icon={CircleAlert} label="Hardware fit" value={dryRun.resource_summary.fits_hardware === null ? "N/A" : dryRun.resource_summary.fits_hardware ? "Estimated fit" : "May not fit"} detail={`${dryRun.resource_summary.available_hardware.ram_gb.toFixed(1)} GB system RAM · ${dryRun.resource_summary.available_hardware.vram_gb === null ? "No detected GPU VRAM" : `${dryRun.resource_summary.available_hardware.vram_gb.toFixed(1)} GB GPU VRAM`}`} tone={dryRun.resource_summary.fits_hardware === false ? "warning" : "success"} />
        <InfoCard icon={GitBranch} label="Graph steps" value={String(dryRun.node_count)} detail={`${dryRun.unresolved_inputs.length} nodes need concrete inputs`} tone="neutral" />
      </div>
      {dryRun.resource_summary.estimated_training_plan && <div className="dataset-quality-check passed"><b>Training-plan estimate · {dryRun.resource_summary.parameters_billions}B · {dryRun.resource_summary.method}</b><small>{dryRun.resource_summary.estimated_training_plan.reason}</small></div>}
      <div className="dataset-quality-check passed"><b>Reproducibility manifest · seed {dryRun.reproducibility_manifest.seed} (not applied)</b><small>Graph SHA-256: {dryRun.reproducibility_manifest.graph_sha256} · AXIOM {dryRun.reproducibility_manifest.software.axiom} · Python {dryRun.reproducibility_manifest.software.python}</small><small>Dependency versions and detected hardware are included in the downloaded JSON. Seed remains unapplied because execution is disabled.</small></div>
      {dryRun.unresolved_inputs.map((input) => <p className="quiet-note" key={input.node_id}>{input.node_id} · {workflowNodeLabels[input.type]}: {input.reason}</p>)}
      <div className="module-list">{dryRun.steps.map((step) => <div className="module-row" key={step.node_id}><span className="module-icon"><CircleCheck size={16} /></span><span className="module-copy"><b>{step.node_id} · {workflowNodeLabels[step.type]}</b><small>Design step only · state: {step.state}</small></span><StatusPill tone="neutral">NOT RUN</StatusPill></div>)}</div>
      {dryRun.warnings.map((warning) => <p className="quiet-note" key={warning}>{warning}</p>)}
    </Surface>}
  </FeaturePage>;
}

function WorkspaceKnowledgePanel() {
  const [bases, setBases] = useState<KnowledgeBaseSummary[]>([]);
  const [selectedBase, setSelectedBase] = useState("");
  const [documents, setDocuments] = useState<KnowledgeDocumentRecord[]>([]);
  const [baseName, setBaseName] = useState("");
  const [description, setDescription] = useState("");
  const [sourcePath, setSourcePath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchPrefix, setSearchPrefix] = useState("");
  const [embeddingModelPath, setEmbeddingModelPath] = useState("");
  const [vectorWeight, setVectorWeight] = useState("0.5");
  const [searchReport, setSearchReport] = useState<KnowledgeSearchReport | null>(null);
  const [searchBusy, setSearchBusy] = useState(false);

  async function refreshBases(preferredId?: string) {
    const result = await axiomApi.knowledgeBases();
    setBases(result.knowledge_bases);
    const nextId = preferredId && result.knowledge_bases.some((item) => item.id === preferredId)
      ? preferredId
      : result.knowledge_bases.some((item) => item.id === selectedBase)
        ? selectedBase
        : result.knowledge_bases[0]?.id || "";
    setSelectedBase(nextId);
    if (nextId) {
      const page = await axiomApi.knowledgeDocuments(nextId);
      setDocuments(page.documents);
    } else {
      setDocuments([]);
    }
  }

  useEffect(() => {
    void refreshBases().catch((cause) => setError(cause instanceof Error ? cause.message : "Knowledge bases are unavailable."));
  }, []);

  async function createBase(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await axiomApi.createKnowledgeBase({ name: baseName, description });
      setBaseName(""); setDescription("");
      await refreshBases(result.knowledge_base.id);
      setNotice("Created " + result.knowledge_base.name + ".");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create the knowledge base.");
    } finally { setBusy(false); }
  }

  async function ingest(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedBase) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await axiomApi.ingestKnowledgeDocument(selectedBase, sourcePath);
      setSourcePath("");
      await refreshBases(selectedBase);
      setNotice("Ingested " + result.document.file_name + "; the source file was left unchanged.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Document ingestion failed.");
    } finally { setBusy(false); }
  }

  async function removeDocument(document: KnowledgeDocumentRecord) {
    if (!selectedBase) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await axiomApi.removeKnowledgeDocument(selectedBase, document.id);
      await refreshBases(selectedBase);
      setNotice("Removed the ingested copy of " + document.file_name + "; the source file was left unchanged.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not remove the ingested document.");
    } finally { setBusy(false); }
  }

  async function searchKnowledge(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedBase || !searchQuery.trim()) return;
    setSearchBusy(true);
    setError("");
    setSearchReport(null);
    try {
      const result = await axiomApi.searchKnowledgeBase(selectedBase, {
        query: searchQuery,
        limit: 8,
        max_documents: 64,
        source_prefixes: searchPrefix.trim() ? [searchPrefix.trim()] : [],
        embedding_model_path: embeddingModelPath.trim() || undefined,
        vector_weight: Number(vectorWeight),
      });
      setSearchReport(result);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Knowledge search failed.");
    } finally {
      setSearchBusy(false);
    }
  }

  async function removeBase() {
    if (!selectedBase) return;
    const current = bases.find((item) => item.id === selectedBase);
    if (!current || !window.confirm("Remove " + current.name + " and its AXIOM-managed ingested copies? Original workspace files will remain untouched.")) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await axiomApi.removeKnowledgeBase(selectedBase);
      await refreshBases();
      setNotice("Removed " + current.name + "; original files were left unchanged.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not remove the knowledge base.");
    } finally { setBusy(false); }
  }

  return <Surface title="Workspace knowledge bases" eyebrow="PRIVATE DOCUMENT INGESTION">
    <p className="quiet-note">Build workspace-scoped collections from local UTF-8 documents. Source files stay in place; AXIOM stores a private, hash-verified copy inside this workspace.</p>
    <form className="integration-form" onSubmit={(event) => void createBase(event)}>
      <label className="field">
        <span className="field-label-row"><span>Knowledge base name</span></span>
        <input value={baseName} onChange={(event) => setBaseName(event.target.value)} maxLength={80} placeholder="Engineering notes" required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Description (optional)</span></span>
        <input value={description} onChange={(event) => setDescription(event.target.value)} maxLength={500} placeholder="Local team documents" />
      </label>
      <div className="integration-form-actions">
        <button type="submit" className="button primary-button" disabled={busy || !baseName.trim()}>{busy ? "Working…" : "Create knowledge base"}</button>
      </div>
    </form>
    <label className="field">
      <span className="field-label-row"><span>Current knowledge base</span></span>
      <select value={selectedBase} onChange={(event) => {
        const value = event.target.value;
        setSelectedBase(value);
        if (value) void axiomApi.knowledgeDocuments(value).then((result) => setDocuments(result.documents)).catch((cause) => setError(cause instanceof Error ? cause.message : "Could not load documents."));
        else setDocuments([]);
      }}>
        <option value="">Choose a knowledge base</option>
        {bases.map((base) => <option key={base.id} value={base.id}>{base.name} · {base.document_count} documents</option>)}
      </select>
    </label>
    {selectedBase && <>
      <form className="integration-form" onSubmit={(event) => void ingest(event)}>
        <label className="field">
          <span className="field-label-row"><span>Workspace-relative document path</span></span>
          <input value={sourcePath} onChange={(event) => setSourcePath(event.target.value)} maxLength={4096} placeholder="documents/guide.md" required />
        </label>
        <div className="integration-form-actions">
          <button type="submit" className="button primary-button" disabled={busy || !sourcePath.trim()}>Ingest document</button>
          <button type="button" className="button secondary-button" onClick={() => void removeBase()} disabled={busy}>Remove knowledge base</button>
          <span className="quiet-note">TXT, Markdown, RST, CSV, JSON, JSONL · 8 MiB per file · UTF-8 only.</span>
        </div>
      </form>
      <Surface title="Search this knowledge base" eyebrow="CITED LOCAL RETRIEVAL">
        <form className="integration-form" onSubmit={(event) => void searchKnowledge(event)}>
          <label className="field">
            <span className="field-label-row"><span>Search query</span><span>{searchQuery.length.toLocaleString()} / 8,192</span></span>
            <input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} maxLength={8192} placeholder="Find local inference runtime details…" required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Source path prefix (optional)</span></span>
            <input value={searchPrefix} onChange={(event) => setSearchPrefix(event.target.value)} maxLength={4096} placeholder="documents/engineering" />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Local embedding model path (optional hybrid search)</span></span>
            <input value={embeddingModelPath} onChange={(event) => setEmbeddingModelPath(event.target.value)} maxLength={4096} placeholder="models/my-encoder" />
          </label>
          {embeddingModelPath.trim() && <label className="field">
            <span className="field-label-row"><span>Vector score weight</span></span>
            <input type="number" min="0" max="1" step="0.05" value={vectorWeight} onChange={(event) => setVectorWeight(event.target.value)} />
          </label>}
          <div className="integration-form-actions">
            <button type="submit" className="button primary-button" disabled={searchBusy || !searchQuery.trim()}>{searchBusy ? "Searching…" : "Search knowledge base"}</button>
            <span className="quiet-note">Bounded lexical search by default; add a trusted local embedding model for hybrid ranking.</span>
          </div>
        </form>
        {searchReport && <div className="knowledge-search-results" role="status">
          <div className="integration-form-actions">
            <StatusPill tone="success">{searchReport.engine === "axiom-hybrid-knowledge-search" ? "HYBRID SEARCH" : "LEXICAL SEARCH"}</StatusPill>
            <span className="quiet-note">{searchReport.total_results} matching chunks · {searchReport.query.chunks_scanned} scanned · {searchReport.query.candidate_documents} documents</span>
          </div>
          {searchReport.results.map((item, index) => <article className="workflow-card" key={item.citation.document_id + ":" + item.citation.chunk_index}>
            <div className="module-copy">
              <b>{index + 1}. {item.citation.file_name}</b>
              <small>{item.citation.source_path} · chars {item.citation.start_char.toLocaleString()}–{item.citation.end_char.toLocaleString()} · score {item.score.toFixed(4)}</small>
            </div>
            <p>{item.snippet}</p>
            <small className="quiet-note">SHA-256 {item.citation.content_sha256} · chunk {item.citation.chunk_index}</small>
          </article>)}
          {searchReport.results.length === 0 && <EmptyState icon={Search} title="No matching chunks" description="Try broader terms or remove the source-path filter." />}
          <p className="quiet-note">{searchReport.scope_note}</p>
        </div>}
      </Surface>
      <div className="module-list">
        {documents.map((document) => <div className="module-row" key={document.id}>
          <span className="module-icon"><Database size={16} /></span>
          <span className="module-copy"><b>{document.file_name}</b><small>{document.source_path} · {document.character_count.toLocaleString()} characters · SHA-256 {document.content_sha256.slice(0, 12)}…</small></span>
          <button type="button" className="button secondary-button" onClick={() => void removeDocument(document)} disabled={busy}>Remove copy</button>
        </div>)}
        {documents.length === 0 && <EmptyState icon={Database} title="No documents yet" description="Ingest a workspace-relative text document to add it to this knowledge base." />}
      </div>
    </>}
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {notice && <div className="quiet-note" role="status">{notice}</div>}
    <p className="quiet-note">Ingested content is kept inside this workspace. It is not uploaded or added to runtime traces. Removing a knowledge base deletes only AXIOM's ingested copies, not original files.</p>
  </Surface>;
}


function LocalRerankerPanel() {
  const [modelPath, setModelPath] = useState("");
  const [query, setQuery] = useState("");
  const [candidateText, setCandidateText] = useState("");
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda" | "rocm" | "mps" | "xpu">("auto");
  const [report, setReport] = useState<LocalRerankingReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const documents = candidateText.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
    setBusy(true);
    setError("");
    setReport(null);
    try {
      setReport(await axiomApi.rerankLocalDocuments({
        model_path: modelPath.trim(), query, documents, device,
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Local reranking could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  async function unload() {
    setBusy(true);
    setError("");
    try {
      await axiomApi.unloadLocalReranker();
      setReport(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The local reranker could not be unloaded.");
    } finally {
      setBusy(false);
    }
  }

  return <Surface
    title="Local cross-encoder reranking"
    eyebrow="DETERMINISTIC LOCAL SCORING"
    action={<button type="button" className="button secondary-button" onClick={() => void unload()} disabled={busy}>{busy ? "Working…" : "Unload reranker"}</button>}
  >
    <form className="integration-form" onSubmit={(event) => void submit(event)}>
      <label className="field">
        <span className="field-label-row"><span>Local reranker model path</span></span>
        <input value={modelPath} onChange={(event) => setModelPath(event.target.value)} placeholder="models/my-reranker" maxLength={4096} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Query</span><span>{query.length.toLocaleString()} / 8,192</span></span>
        <input value={query} onChange={(event) => setQuery(event.target.value)} maxLength={8192} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Candidate documents (one per line)</span></span>
        <textarea value={candidateText} onChange={(event) => setCandidateText(event.target.value)} rows={5} placeholder={"First candidate document\nSecond candidate document"} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Execution device</span></span>
        <select aria-label="Local reranker execution device" value={device} onChange={(event) => setDevice(event.target.value as typeof device)}>
          <option value="auto">Automatic</option>
          <option value="cpu">CPU</option>
          <option value="cuda">CUDA</option>
          <option value="rocm">ROCm</option>
          <option value="mps">Metal / MPS</option>
          <option value="xpu">Intel XPU</option>
        </select>
      </label>
      <div className="integration-form-actions">
        <button type="submit" className="button primary-button" disabled={busy || !modelPath.trim() || !query.trim() || !candidateText.trim()}>{busy ? "Scoring…" : "Rerank candidates locally"}</button>
        <span className="quiet-note">Stable score ties preserve input order; text is not saved.</span>
      </div>
    </form>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {report && <div className="reranking-result" role="status">
      <StatusPill tone="success">RERANKING COMPLETE</StatusPill>
      <h3>{report.model.name}</h3>
      <p>{report.results.length} candidates · {report.device} · {report.model.score_mode.replaceAll("_", " ")}</p>
      <div className="module-list">
        {report.results.map((item) => <div className="module-row" key={item.document_index}>
          <span className="module-icon">{item.rank}</span>
          <span className="module-copy"><b>Candidate {item.document_index}</b><small>{item.document_characters.toLocaleString()} characters</small></span>
          <StatusPill tone="neutral">{item.score.toFixed(6)}</StatusPill>
        </div>)}
      </div>
      <p className="quiet-note">Scores are ranking signals, not calibrated relevance probabilities. Query and document text are not returned or saved.</p>
    </div>}
  </Surface>;
}




function LocalSpeechPanel() {
  const [whisperModel, setWhisperModel] = useState("");
  const [audioPath, setAudioPath] = useState("");
  const [language, setLanguage] = useState("auto");
  const [threads, setThreads] = useState("4");
  const [useWhisperAccelerator, setUseWhisperAccelerator] = useState(false);
  const [transcription, setTranscription] = useState<LocalSpeechTranscriptionReport | null>(null);
  const [transcribing, setTranscribing] = useState(false);

  const [piperModel, setPiperModel] = useState("");
  const [speechText, setSpeechText] = useState("");
  const [speakerId, setSpeakerId] = useState("0");
  const [usePiperAccelerator, setUsePiperAccelerator] = useState(false);
  const [synthesis, setSynthesis] = useState<LocalSpeechSynthesisReport | null>(null);
  const [synthesizing, setSynthesizing] = useState(false);
  const [error, setError] = useState("");

  async function transcribe(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setTranscribing(true);
    setError("");
    setTranscription(null);
    try {
      setTranscription(await axiomApi.transcribeLocalAudio({
        model_path: whisperModel.trim(),
        audio_path: audioPath.trim(),
        language,
        threads: Number(threads),
        use_accelerator: useWhisperAccelerator,
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Local speech transcription failed.");
    } finally {
      setTranscribing(false);
    }
  }

  async function synthesize(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSynthesizing(true);
    setError("");
    setSynthesis(null);
    try {
      setSynthesis(await axiomApi.synthesizeLocalSpeech({
        model_path: piperModel.trim(),
        text: speechText,
        speaker_id: Number(speakerId),
        use_accelerator: usePiperAccelerator,
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Local speech synthesis failed.");
    } finally {
      setSynthesizing(false);
    }
  }

  return <Surface title="Local speech" eyebrow="OPT-IN SPEECH-TO-TEXT AND TEXT-TO-SPEECH">
    <div className="info-grid">
      <div>
        <h3>Speech to text</h3>
        <p className="quiet-note">Uses an installed whisper.cpp executable and a local GGML .bin model. Audio must already be in the active workspace.</p>
        <form className="integration-form" onSubmit={(event) => void transcribe(event)}>
          <label className="field">
            <span className="field-label-row"><span>Whisper model file</span></span>
            <input value={whisperModel} onChange={(event) => setWhisperModel(event.target.value)} placeholder="/home/user/models/ggml-base.bin" maxLength={4096} required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Workspace audio path</span><span>WAV · MP3 · FLAC · OGG · max 64 MiB</span></span>
            <input value={audioPath} onChange={(event) => setAudioPath(event.target.value)} placeholder="data/audio/meeting.wav" maxLength={4096} required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Language</span></span>
            <input value={language} onChange={(event) => setLanguage(event.target.value.toLowerCase())} placeholder="auto or en" maxLength={4} required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>CPU threads</span></span>
            <input type="number" min={1} max={16} step={1} value={threads} onChange={(event) => setThreads(event.target.value)} required />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={useWhisperAccelerator} onChange={(event) => setUseWhisperAccelerator(event.target.checked)} />
            <span>Allow whisper.cpp to select an accelerator (otherwise CPU only)</span>
          </label>
          <div className="integration-form-actions">
            <button type="submit" className="button primary-button" disabled={transcribing || !whisperModel.trim() || !audioPath.trim() || !/^(auto|[a-z]{2,3})$/.test(language) || !Number.isInteger(Number(threads)) || Number(threads) < 1 || Number(threads) > 16}>{transcribing ? "Transcribing locally…" : "Transcribe audio"}</button>
          </div>
        </form>
        {transcription && <div className="embedding-result" role="status">
          <StatusPill tone="success">TRANSCRIPTION COMPLETE</StatusPill>
          <h3>{transcription.model}</h3>
          <p className="quiet-note">{transcription.audio.format.toUpperCase()} · {transcription.audio.size_bytes.toLocaleString()} bytes · {transcription.execution.device} · {transcription.execution.threads} threads</p>
          <p>{transcription.transcript}</p>
          <p className="quiet-note">{transcription.scope_note}</p>
        </div>}
      </div>
      <div>
        <h3>Text to speech</h3>
        <p className="quiet-note">Uses an installed Piper executable and a local ONNX voice model with its adjacent .onnx.json configuration.</p>
        <form className="integration-form" onSubmit={(event) => void synthesize(event)}>
          <label className="field">
            <span className="field-label-row"><span>Piper voice model file</span></span>
            <input value={piperModel} onChange={(event) => setPiperModel(event.target.value)} placeholder="/home/user/models/en_US-local.onnx" maxLength={4096} required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Text to speak</span><span>{speechText.length.toLocaleString()} / 4,096</span></span>
            <textarea value={speechText} onChange={(event) => setSpeechText(event.target.value)} rows={5} maxLength={4096} placeholder="Enter text for local speech synthesis…" required />
          </label>
          <label className="field">
            <span className="field-label-row"><span>Speaker ID</span></span>
            <input type="number" min={0} max={255} step={1} value={speakerId} onChange={(event) => setSpeakerId(event.target.value)} required />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={usePiperAccelerator} onChange={(event) => setUsePiperAccelerator(event.target.checked)} />
            <span>Use Piper CUDA when the installed runtime supports it (otherwise CPU)</span>
          </label>
          <div className="integration-form-actions">
            <button type="submit" className="button primary-button" disabled={synthesizing || !piperModel.trim() || !speechText.trim() || speechText.length > 4096 || !Number.isInteger(Number(speakerId)) || Number(speakerId) < 0 || Number(speakerId) > 255}>{synthesizing ? "Synthesizing locally…" : "Synthesize speech"}</button>
          </div>
        </form>
        {synthesis && <div className="embedding-result" role="status">
          <StatusPill tone="success">SPEECH GENERATED</StatusPill>
          <h3>{synthesis.model}</h3>
          <p className="quiet-note">{synthesis.audio.duration_seconds.toFixed(2)} seconds · {synthesis.audio.sample_rate_hz.toLocaleString()} Hz · {synthesis.audio.size_bytes.toLocaleString()} bytes · {synthesis.execution.device}</p>
          <audio controls preload="none" aria-label="Locally generated speech" src={"data:audio/wav;base64," + synthesis.audio_base64} />
          <p className="quiet-note">{synthesis.scope_note}</p>
        </div>}
      </div>
    </div>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    <p className="quiet-note">Model files must already exist under configured trusted speech model roots. AXIOM does not download models or send audio/text to cloud services. Accelerator execution is explicit and disabled by default.</p>
  </Surface>;
}


function LocalVisionPanel() {
  const [model, setModel] = useState("");
  const [imagePath, setImagePath] = useState("");
  const [prompt, setPrompt] = useState("Describe the image accurately. Separate observations from uncertainty.");
  const [maxNewTokens, setMaxNewTokens] = useState("256");
  const [report, setReport] = useState<LocalVisionReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setReport(null);
    try {
      setReport(await axiomApi.analyzeLocalVision({
        model: model.trim(),
        image_path: imagePath.trim(),
        prompt,
        max_new_tokens: Number(maxNewTokens),
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Local image understanding failed.");
    } finally {
      setBusy(false);
    }
  }

  return <Surface
    title="Local image understanding"
    eyebrow="OPT-IN MULTIMODAL INFERENCE"
  >
    <form className="integration-form" onSubmit={(event) => void submit(event)}>
      <label className="field">
        <span className="field-label-row"><span>Installed local vision model</span></span>
        <input value={model} onChange={(event) => setModel(event.target.value)} placeholder="llava:latest" maxLength={120} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Workspace image path</span><span>PNG or JPEG · maximum 8 MiB</span></span>
        <input value={imagePath} onChange={(event) => setImagePath(event.target.value)} placeholder="data/images/sample.png" maxLength={4096} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Image question</span><span>{prompt.length.toLocaleString()} / 8,192</span></span>
        <textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={3} maxLength={8192} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Maximum response tokens</span></span>
        <input type="number" min={1} max={1024} step={1} value={maxNewTokens} onChange={(event) => setMaxNewTokens(event.target.value)} required />
      </label>
      <div className="integration-form-actions">
        <button type="submit" className="button primary-button" disabled={busy || !model.trim() || !imagePath.trim() || !prompt.trim() || !Number.isInteger(Number(maxNewTokens)) || Number(maxNewTokens) < 1 || Number(maxNewTokens) > 1024}>{busy ? "Analyzing locally…" : "Analyze image locally"}</button>
        <span className="quiet-note">Nothing runs until you submit. The image and question go only to the local Ollama loopback service; the model must already be installed and advertise vision capability.</span>
      </div>
    </form>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {report && <div className="embedding-result" role="status">
      <StatusPill tone="success">LOCAL VISION COMPLETE</StatusPill>
      <h3>{report.model}</h3>
      <p>{report.image.format.toUpperCase()} · {report.image.width.toLocaleString()} × {report.image.height.toLocaleString()} · {report.image.size_bytes.toLocaleString()} bytes · {report.generation.max_new_tokens} max tokens</p>
      <p className="quiet-note">{report.response}</p>
      <p className="quiet-note">{report.scope_note}</p>
    </div>}
  </Surface>;
}


function LocalEmbeddingsPanel() {
  const [modelPath, setModelPath] = useState("");
  const [sourceText, setSourceText] = useState("");
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda" | "rocm" | "mps" | "xpu">("auto");
  const [report, setReport] = useState<LocalEmbeddingsReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [unloading, setUnloading] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setReport(null);
    try {
      setReport(await axiomApi.embedLocalTexts({
        model_path: modelPath.trim(),
        texts: [sourceText],
        device,
      }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Local embeddings could not be generated.");
    } finally {
      setBusy(false);
    }
  }

  async function unload() {
    setUnloading(true);
    setError("");
    try {
      await axiomApi.unloadLocalEmbeddings();
      setReport(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The local embedding model could not be unloaded.");
    } finally {
      setUnloading(false);
    }
  }

  return <Surface
    title="Local text embeddings"
    eyebrow="LOCAL RETRIEVAL FOUNDATION"
    action={<button type="button" className="button secondary-button" onClick={() => void unload()} disabled={unloading || busy}>{unloading ? "Unloading…" : "Unload model"}</button>}
  >
    <form className="integration-form" onSubmit={(event) => void submit(event)}>
      <label className="field">
        <span className="field-label-row"><span>Local embedding model path</span></span>
        <input value={modelPath} onChange={(event) => setModelPath(event.target.value)} placeholder="models/my-encoder" maxLength={4096} required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Text to embed</span><span>{sourceText.length.toLocaleString()} / 65,536</span></span>
        <textarea value={sourceText} onChange={(event) => setSourceText(event.target.value)} rows={4} maxLength={65536} placeholder="Enter text to embed locally…" required />
      </label>
      <label className="field">
        <span className="field-label-row"><span>Execution device</span></span>
        <select aria-label="Local embedding execution device" value={device} onChange={(event) => setDevice(event.target.value as typeof device)}>
          <option value="auto">Automatic</option>
          <option value="cpu">CPU</option>
          <option value="cuda">CUDA</option>
          <option value="rocm">ROCm</option>
          <option value="mps">Metal / MPS</option>
          <option value="xpu">Intel XPU</option>
        </select>
      </label>
      <div className="integration-form-actions">
        <button type="submit" className="button primary-button" disabled={busy || !modelPath.trim() || !sourceText.trim()}>{busy ? "Generating…" : "Generate local embeddings"}</button>
        <span className="quiet-note">No model download, cloud call, or source-text persistence.</span>
      </div>
    </form>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {report && <div className="embedding-result" role="status">
      <StatusPill tone="success">LOCAL EMBEDDINGS READY</StatusPill>
      <h3>{report.model.name}</h3>
      <p>{report.model.dimension.toLocaleString()} dimensions · {report.request.chunk_count} chunk(s) · {report.device} · {report.request.normalized ? "L2 normalized" : "not normalized"}</p>
      <p className="quiet-note">Vectors are held in this response only. The source text is not returned or saved.</p>
    </div>}
  </Surface>;
}


function Runtime() {
  const [snapshot, setSnapshot] = useState<RuntimeSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      setSnapshot(await axiomApi.runtime());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Runtime status unavailable.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void refresh(); }, []);
  const hardware = snapshot?.hardware;
  const statusTone: Tone = hardware ? "success" : "warning";

  return <FeaturePage page="runtime" actions={<button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCcw size={16} /> {loading ? "Checking" : "Refresh status"}</button>}>
    <div className="runtime-banner"><div className="runtime-state-icon"><RadioTower size={20} /></div><div><StatusPill tone={statusTone}>{loading ? "CHECKING" : hardware ? "HARDWARE READY" : "HARDWARE UNAVAILABLE"}</StatusPill><h2>Local runtime and inference</h2><p>{error || "Hardware detection is live. Run AXIOM-native inference directly, compare local execution runtimes in Engine Fabric, or use the unified LLM client to switch providers."}</p></div><code>axiom mcp serve</code></div>
    <div className="info-grid"><InfoCard icon={Cpu} label="Processor" value={hardware?.architecture || "—"} detail={hardware ? `${hardware.cpu_cores} CPU cores` : loading ? "Checking" : "Unavailable"} tone={hardware ? "success" : "neutral"} /><InfoCard icon={HardDrive} label="System memory" value={hardware ? `${hardware.ram_gb.toFixed(1)} GB` : "—"} detail="Detected locally" tone={hardware ? "success" : "neutral"} /><InfoCard icon={Zap} label="GPU memory" value={hardware?.vram_gb === null || hardware?.vram_gb === undefined ? "Not detected" : `${hardware.vram_gb.toFixed(1)} GB`} detail={hardware?.gpu_name || "No compatible GPU reported"} tone={hardware?.cuda_available ? "success" : "warning"} /></div>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    <LocalAxiomEnginePanel />
    <EngineServingProfilesPanel />
    <LocalEngineFabricPanel />
    <LocalInferencePanel />
    <LocalSpeechPanel />
    <LocalVisionPanel />
    <LocalEmbeddingsPanel />
    <LocalRerankerPanel />
    <WorkspaceKnowledgePanel />
    <LLMClientPanel />
    <RuntimeTracePanel />
    <EngineTelemetryMonitor />
    <RuntimeConnectorPanel />
  </FeaturePage>;
}

function MCP({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [policy, setPolicy] = useState<McpToolPolicy | null>(null);
  const [selectedProfile, setSelectedProfile] = useState("default");
  const [allowedTools, setAllowedTools] = useState<string[]>([]);
  const [newProfileName, setNewProfileName] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [serverInventory, setServerInventory] = useState<McpServerInventory | null>(null);
  const [serverInventoryError, setServerInventoryError] = useState("");
  const [handshakeResults, setHandshakeResults] = useState<Record<string, McpServerHandshake>>({});
  const [inspectingServer, setInspectingServer] = useState("");
  const [schemaResults, setSchemaResults] = useState<Record<string, McpSchemaInspection>>({});
  const [inspectingSchemas, setInspectingSchemas] = useState("");
  const [serverTrustDrafts, setServerTrustDrafts] = useState<Record<string, McpServerTrustUpdate>>({});
  const [savingServerTrust, setSavingServerTrust] = useState("");
  const [pluginRegistry, setPluginRegistry] = useState<PluginManifestRegistry | null>(null);
  const [pluginRegistryError, setPluginRegistryError] = useState("");
  const [pluginManifestDraft, setPluginManifestDraft] = useState("");
  const [selectedPluginId, setSelectedPluginId] = useState("");
  const [pluginGrantDraft, setPluginGrantDraft] = useState<Record<string, string[]>>({});
  const [pluginSaving, setPluginSaving] = useState(false);

  const refresh = async () => {
    setLoading(true);
    setError("");
    setServerInventoryError("");
    setPluginRegistryError("");
    const [policyResult, inventoryResult, pluginResult] = await Promise.allSettled([
      axiomApi.mcpToolPolicy(),
      axiomApi.mcpServerInventory(),
      axiomApi.pluginManifestRegistry(),
    ]);
    if (policyResult.status === "fulfilled") {
      const result = policyResult.value;
      setPolicy(result);
      setSelectedProfile(result.active_profile);
      const active = result.profiles.find((profile) => profile.name === result.active_profile);
      setAllowedTools(active?.allowed_tools || []);
    } else {
      setError(policyResult.reason instanceof Error ? policyResult.reason.message : "MCP permissions unavailable.");
    }
    if (inventoryResult.status === "fulfilled") {
      setServerInventory(inventoryResult.value);
      setServerTrustDrafts(Object.fromEntries(inventoryResult.value.servers.map((server) => [server.name, {
        trust_status: server.trust_status,
        owner_type: server.owner_type,
        owner_label: server.owner_label,
      }])));
      setHandshakeResults({});
      setSchemaResults({});
    } else {
      setServerInventoryError(inventoryResult.reason instanceof Error ? inventoryResult.reason.message : "MCP server inventory unavailable.");
    }
    if (pluginResult.status === "fulfilled") {
      const result = pluginResult.value;
      setPluginRegistry(result);
      const selected = result.manifests.find((record) => record.manifest.id === selectedPluginId)
        || result.manifests[0];
      setSelectedPluginId(selected?.manifest.id || "");
      setPluginGrantDraft(Object.fromEntries(
        (selected?.granted_tools || []).map((grant) => [grant.name, grant.scopes]),
      ));
    } else {
      setPluginRegistryError(pluginResult.reason instanceof Error ? pluginResult.reason.message : "Plugin manifest registry unavailable.");
    }
    setLoading(false);
  };

  const selectPlugin = (record: PluginManifestRecord | undefined) => {
    setSelectedPluginId(record?.manifest.id || "");
    setPluginGrantDraft(Object.fromEntries(
      (record?.granted_tools || []).map((grant) => [grant.name, grant.scopes]),
    ));
  };

  const registerPlugin = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setPluginSaving(true);
    setPluginRegistryError("");
    try {
      const parsed: unknown = JSON.parse(pluginManifestDraft);
      const result = await axiomApi.registerPluginManifest(parsed);
      const refreshed = await axiomApi.pluginManifestRegistry();
      setPluginRegistry(refreshed);
      const registered = refreshed.manifests.find((record) => record.manifest.id === result.manifest.id);
      selectPlugin(registered);
      setPluginManifestDraft("");
      onNotify(`Registered declarative plugin ${result.manifest.id} ${result.manifest.version}; permissions remain denied.`, "success");
    } catch (cause) {
      setPluginRegistryError(cause instanceof Error ? cause.message : "Plugin manifest could not be registered.");
    } finally {
      setPluginSaving(false);
    }
  };

  const togglePluginScope = (toolName: string, scope: string, checked: boolean) => {
    setPluginGrantDraft((current) => {
      const nextScopes = new Set(current[toolName] || []);
      if (checked) nextScopes.add(scope);
      else nextScopes.delete(scope);
      const next = { ...current };
      if (nextScopes.size) next[toolName] = [...nextScopes].sort();
      else delete next[toolName];
      return next;
    });
  };

  const savePluginGrant = async () => {
    const selected = pluginRegistry?.manifests.find((record) => record.manifest.id === selectedPluginId);
    if (!selected) return;
    setPluginSaving(true);
    setPluginRegistryError("");
    try {
      await axiomApi.grantPluginPermissions(selectedPluginId, {
        manifest_sha256: selected.sha256,
        tools: Object.entries(pluginGrantDraft)
          .filter(([, scopes]) => scopes.length > 0)
          .map(([name, scopes]) => ({ name, scopes: [...scopes].sort() })),
      });
      const refreshed = await axiomApi.pluginManifestRegistry();
      setPluginRegistry(refreshed);
      const updated = refreshed.manifests.find((record) => record.manifest.id === selectedPluginId);
      selectPlugin(updated);
      onNotify(`Saved scoped grants for ${selectedPluginId}.`, "success");
    } catch (cause) {
      setPluginRegistryError(cause instanceof Error ? cause.message : "Plugin permissions could not be saved.");
    } finally {
      setPluginSaving(false);
    }
  };

  const revokePluginGrant = async () => {
    if (!selectedPluginId) return;
    setPluginSaving(true);
    setPluginRegistryError("");
    try {
      await axiomApi.revokePluginPermissions(selectedPluginId);
      const refreshed = await axiomApi.pluginManifestRegistry();
      setPluginRegistry(refreshed);
      const updated = refreshed.manifests.find((record) => record.manifest.id === selectedPluginId);
      selectPlugin(updated);
      onNotify(`Revoked all plugin permissions for ${selectedPluginId}.`, "success");
    } catch (cause) {
      setPluginRegistryError(cause instanceof Error ? cause.message : "Plugin permissions could not be revoked.");
    } finally {
      setPluginSaving(false);
    }
  };

  const inspectServerHandshake = async (name: string) => {
    setInspectingServer(name);
    setServerInventoryError("");
    try {
      const result = await axiomApi.inspectMcpServer(name);
      setHandshakeResults((current) => ({ ...current, [name]: result }));
      if (result.connection_state_persisted && result.connection_state) {
        setServerInventory((current) => current ? {
          ...current,
          servers: current.servers.map((server) => server.name === name ? {
            ...server,
            connection_state: result.connection_state!,
            last_inspected_at: result.last_inspected_at ?? null,
            last_connection_error: result.last_connection_error ?? null,
          } : server),
        } : current);
      }
      onNotify(
        result.status === "ok"
          ? `MCP handshake completed for ${name}.`
          : `MCP handshake ${result.status}: ${result.message || "protocol negotiation failed"}`,
        result.status === "ok" ? "success" : "warning",
      );
    } catch (cause) {
      setServerInventoryError(cause instanceof Error ? cause.message : "MCP handshake could not be inspected.");
    } finally {
      setInspectingServer("");
    }
  };

  const updateServerTrustDraft = (name: string, update: Partial<McpServerTrustUpdate>) => {
    setServerTrustDrafts((current) => {
      const server = serverInventory?.servers.find((item) => item.name === name);
      const fallback: McpServerTrustUpdate = {
        trust_status: server?.trust_status || "unverified",
        owner_type: server?.owner_type || "unknown",
        owner_label: server?.owner_label || null,
      };
      return { ...current, [name]: { ...(current[name] || fallback), ...update } };
    });
  };

  const saveServerTrust = async (name: string) => {
    const draft = serverTrustDrafts[name];
    if (!draft) return;
    setSavingServerTrust(name);
    setServerInventoryError("");
    try {
      const result = await axiomApi.updateMcpServerTrust(name, draft);
      setServerInventory((current) => current ? {
        ...current,
        servers: current.servers.map((server) => server.name === name ? {
          ...server,
          trust_status: result.trust_status,
          owner_type: result.owner_type,
          owner_label: result.owner_label,
          ownership_verified: false,
        } : server),
      } : current);
      setHandshakeResults((current) => Object.fromEntries(Object.entries(current).filter(([serverName]) => serverName !== name)));
      setSchemaResults((current) => Object.fromEntries(Object.entries(current).filter(([serverName]) => serverName !== name)));
      onNotify(`Saved trust and ownership for ${name}.`, "success");
    } catch (cause) {
      setServerInventoryError(cause instanceof Error ? cause.message : "MCP trust metadata could not be saved.");
    } finally {
      setSavingServerTrust("");
    }
  };

  const inspectServerSchemas = async (name: string) => {
    setInspectingSchemas(name);
    setServerInventoryError("");
    try {
      const result = await axiomApi.inspectMcpServerSchemas(name);
      setSchemaResults((current) => ({ ...current, [name]: result }));
      if (result.connection_state_persisted && result.connection_state) {
        setServerInventory((current) => current ? {
          ...current,
          servers: current.servers.map((server) => server.name === name ? {
            ...server,
            connection_state: result.connection_state!,
            last_inspected_at: result.last_inspected_at ?? null,
            last_connection_error: result.last_connection_error ?? null,
          } : server),
        } : current);
      }
      onNotify(
        result.status === "ok"
          ? `Read-only schemas loaded for ${name}.`
          : `Schema inspection ${result.status}: ${result.message || "metadata could not be loaded"}`,
        result.status === "ok" ? "success" : "warning",
      );
    } catch (cause) {
      setServerInventoryError(cause instanceof Error ? cause.message : "MCP schemas could not be inspected.");
    } finally {
      setInspectingSchemas("");
    }
  };

  useEffect(() => { void refresh(); }, []);

  const selectProfile = (name: string) => {
    setSelectedProfile(name);
    setAllowedTools(policy?.profiles.find((profile) => profile.name === name)?.allowed_tools || []);
  };

  const savePermissions = async () => {
    setSaving(true);
    setError("");
    try {
      const result = await axiomApi.saveMcpToolProfile(selectedProfile, allowedTools);
      setPolicy((current) => current ? {
        ...current,
        profiles: current.profiles.map((profile) => profile.name === selectedProfile ? result.profile : profile),
      } : current);
      setAllowedTools(result.profile.allowed_tools);
      onNotify(`Tool permissions saved for ${selectedProfile}.`, "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "MCP permissions could not be saved.");
    } finally {
      setSaving(false);
    }
  };

  const activateProfile = async () => {
    setSaving(true);
    setError("");
    try {
      const saved = await axiomApi.saveMcpToolProfile(selectedProfile, allowedTools);
      await axiomApi.setActiveMcpProfile(selectedProfile);
      setPolicy((current) => current ? {
        ...current,
        active_profile: selectedProfile,
        profiles: current.profiles.map((profile) => profile.name === selectedProfile ? saved.profile : profile),
      } : current);
      setAllowedTools(saved.profile.allowed_tools);
      onNotify(`MCP server now enforces ${selectedProfile}.`, "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Active MCP profile could not be changed.");
    } finally {
      setSaving(false);
    }
  };

  const createProfile = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSaving(true);
    setError("");
    try {
      const profileName = newProfileName.trim();
      if (policy?.profiles.some((profile) => profile.name === profileName)) {
        setError("A profile with that name already exists.");
        return;
      }
      const result = await axiomApi.createMcpToolProfile(profileName);
      setNewProfileName("");
      setPolicy((current) => current ? { ...current, profiles: [...current.profiles, result.profile] } : current);
      setSelectedProfile(profileName);
      setAllowedTools([]);
      onNotify(`Created default-deny profile ${profileName}.`, "success");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Profile could not be created.");
    } finally {
      setSaving(false);
    }
  };

  const toggleTool = (name: string, checked: boolean) => {
    setAllowedTools((current) => checked
      ? [...new Set([...current, name])]
      : current.filter((tool) => tool !== name));
  };

  const activeProfile = policy?.active_profile || "—";
  const profileNameExists = policy?.profiles.some((profile) => profile.name === newProfileName.trim()) || false;
  return <FeaturePage page="mcp" actions={<button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCcw size={16} /> {loading ? "Loading" : "Refresh policy"}</button>}>
    <div className="info-grid">
      <InfoCard icon={Network} label="MCP server" value="CLI" detail="Policy enforced per tool call" tone="neutral" />
      <InfoCard icon={ShieldCheck} label="Active profile" value={activeProfile} detail={`${policy?.profiles.find((profile) => profile.name === activeProfile)?.allowed_tools.length || 0} tools allowed`} tone={policy ? "success" : "neutral"} />
      <InfoCard icon={LockKeyhole} label="Default access" value="Deny" detail="No tools granted until explicitly enabled" tone="warning" />
    </div>
    <Surface title="Registered MCP servers" eyebrow="PASSIVE INVENTORY">
      {serverInventoryError && <InlineAlert tone="warning" role="alert">{serverInventoryError}</InlineAlert>}
      {serverInventory ? serverInventory.servers.length ? <div className="permission-list">
        {serverInventory.servers.map((server) => {
          const result = handshakeResults[server.name];
          const trustDraft = serverTrustDrafts[server.name] || {
            trust_status: server.trust_status,
            owner_type: server.owner_type,
            owner_label: server.owner_label,
          };
          const busy = inspectingServer === server.name;
          const trusted = server.trust_status === "trusted";
          return <div className="diag-list" key={server.name}>
            <div className="permission-row">
              <span>
                <b>{server.name}</b>
                <small>{server.transport.toUpperCase()} · {server.executable || "No command configured"} · {server.argument_count} arguments · {server.connection_state.replace("_", " ")}</small>
              </span>
              <div className="integration-form-actions">
                <button type="button" className="button secondary-button" onClick={() => void inspectServerHandshake(server.name)} disabled={!server.configured || !trusted || Boolean(inspectingServer) || Boolean(inspectingSchemas) || Boolean(savingServerTrust)}>
                  {busy ? "Negotiating…" : "Inspect handshake"}
                </button>
                <button type="button" className="button secondary-button" onClick={() => void inspectServerSchemas(server.name)} disabled={!server.configured || !trusted || Boolean(inspectingServer) || Boolean(inspectingSchemas) || Boolean(savingServerTrust)}>
                  {inspectingSchemas === server.name ? "Browsing…" : "Browse schemas"}
                </button>
              </div>
            </div>
            <div className="mcp-server-trust">
              <div className="field-label-row">
                <StatusPill tone={server.trust_status === "trusted" ? "success" : server.trust_status === "blocked" ? "danger" : "warning"}>{server.trust_status.toUpperCase()}</StatusPill>
                <span className="quiet-note">{server.connection_state === "not_inspected" ? "Not inspected" : `Last check: ${server.connection_state}`}{server.last_inspected_at ? ` · ${new Date(server.last_inspected_at).toLocaleString()}` : ""}{server.last_connection_error ? ` · ${server.last_connection_error}` : ""}</span>
              </div>
              <div className="mcp-server-trust-fields">
                <label className="field">
                  <span className="field-label-row"><span>Trust</span></span>
                  <select aria-label={`Trust status for ${server.name}`} value={trustDraft.trust_status} onChange={(event) => updateServerTrustDraft(server.name, { trust_status: event.target.value as McpServerTrustUpdate["trust_status"] })}>
                    <option value="unverified">Unverified</option>
                    <option value="trusted">Trusted</option>
                    <option value="blocked">Blocked</option>
                  </select>
                </label>
                <label className="field">
                  <span className="field-label-row"><span>Owner type</span></span>
                  <select aria-label={`Owner type for ${server.name}`} value={trustDraft.owner_type} onChange={(event) => updateServerTrustDraft(server.name, { owner_type: event.target.value as McpServerTrustUpdate["owner_type"] })}>
                    <option value="unknown">Unknown</option>
                    <option value="workspace">Workspace</option>
                    <option value="external">External</option>
                  </select>
                </label>
                <label className="field">
                  <span className="field-label-row"><span>Owner label</span></span>
                  <input aria-label={`Owner label for ${server.name}`} maxLength={96} value={trustDraft.owner_label || ""} onChange={(event) => updateServerTrustDraft(server.name, { owner_label: event.target.value || null })} placeholder="Optional, user-declared label" />
                </label>
                <button type="button" className="button secondary-button" onClick={() => void saveServerTrust(server.name)} disabled={Boolean(savingServerTrust)}>
                  {savingServerTrust === server.name ? "Saving…" : "Save trust"}
                </button>
              </div>
              <p className="quiet-note">
                Ownership is user-declared and not verified. {trusted ? "This server may be explicitly inspected." : server.trust_status === "blocked" ? "Blocked servers cannot be started by inspection." : "Mark the server trusted before handshake or schema inspection."}
              </p>
            </div>
            {result && <div className="quiet-note" role="status">
              <StatusPill tone={result.status === "ok" ? "success" : "warning"}>{result.status === "ok" ? "HANDSHAKE OK" : result.status.toUpperCase()}</StatusPill>
              {result.status === "ok"
                ? ` ${result.server_name || server.name} · protocol ${result.protocol_version || "not reported"} · ${result.server_version || "version not reported"} · ${Object.entries(result.capabilities || {}).filter(([, enabled]) => enabled).map(([key]) => key).join(", ") || "no capabilities reported"} · ${result.duration_ms} ms`
                : ` ${result.message || "Protocol negotiation did not complete."}`}
              <span> · no tools executed · no schemas enumerated</span>
            </div>}
            {schemaResults[server.name] && <div className="mcp-schema-results" aria-label={`Schemas for ${server.name}`}>
              {schemaResults[server.name].status === "ok" ? <>
                <div className="field-label-row">
                  <b>Advertised schemas</b>
                  <StatusPill tone="success">READ ONLY</StatusPill>
                </div>
                <p className="quiet-note">
                  {schemaResults[server.name].tools?.length || 0} tools · {schemaResults[server.name].resources?.length || 0} resources · {schemaResults[server.name].resource_templates?.length || 0} templates · {schemaResults[server.name].duration_ms} ms
                  {Object.values(schemaResults[server.name].truncated || {}).some(Boolean) ? " · list truncated at the safety limit" : ""}{schemaResults[server.name].resource_templates_supported === false ? " · server does not support resource templates" : ""}
                </p>
                {(schemaResults[server.name].tools || []).map((tool) => <details className="mcp-schema-detail" key={tool.name}>
                  <summary><b>{tool.name}</b>{tool.description ? ` · ${tool.description}` : ""}</summary>
                  <pre className="plan-reproducible-json mcp-schema-preview">{JSON.stringify(tool.input_schema, null, 2)}</pre>
                  {tool.output_schema && <pre className="plan-reproducible-json mcp-schema-preview">{JSON.stringify(tool.output_schema, null, 2)}</pre>}
                </details>)}
                {[...(schemaResults[server.name].resources || []).map((resource) => ({ kind: "Resource", name: resource.name, uri: resource.uri, mime: resource.mime_type })),
                  ...(schemaResults[server.name].resource_templates || []).map((resource) => ({ kind: "Template", name: resource.name, uri: resource.uri_template, mime: resource.mime_type }))].map((resource, index) =>
                  <div className="permission-row" key={`${resource.kind}-${resource.name}-${index}`}>
                    <span><b>{resource.kind}: {resource.name || "Unnamed"}</b><small>{resource.uri || "URI redacted"} · {resource.mime || "MIME type not reported"}</small></span>
                  </div>
                )}
                <p className="quiet-note">Schemas only. No tools were invoked, no resources were read, and no prompts were executed.</p>
              </> : <InlineAlert tone="warning" role="alert">{schemaResults[server.name].message || "Schema inspection did not complete."}</InlineAlert>}
            </div>}
          </div>;
        })}
      </div> : <EmptyState icon={Network} title="No MCP servers registered" description="Add a stdio MCP server with axiom integration add to see it here. Inventory is passive and does not start processes." /> : <div className="loading-state" role="status">Loading registered MCP servers…</div>}
      <div className="surface-divider" />
      <Callout tone="warning" title="Trusted servers only">New MCP servers are unverified by default. Save the server as Trusted before either inspection action can start its process; Blocked servers remain disabled. Each inspection uses a time limit and the MCP SDK's minimal child environment. Handshake negotiates protocol metadata; Browse schemas requests only tools/list, resources/list and resource-template list metadata. Neither action calls tools, reads resources, runs prompts, or forwards AXIOM credentials to the child.</Callout>
      <p className="quiet-note">{serverInventory?.inspection_note || "Registered server information is read without starting external processes."} Use axiom integration trust NAME trusted before axiom integration handshake NAME from the CLI.</p>
    </Surface>
    <Surface title="Declarative plugin manifests" eyebrow="VERSIONED / DEFAULT DENY">
      <p className="quiet-note">Register strict JSON manifests to declare plugin identity, versions, tools, and requested scopes. Registration never grants access. Grants are pinned to the exact SHA-256 manifest fingerprint; registering a newer version marks previous grants stale and denies them.</p>
      {pluginRegistryError && <InlineAlert tone="warning" role="alert">{pluginRegistryError}</InlineAlert>}
      <form className="profile-create-form" onSubmit={(event) => void registerPlugin(event)}>
        <label className="field">
          <span className="field-label-row"><span>Plugin manifest JSON</span><span className="quiet-note">{pluginManifestDraft.length.toLocaleString()} / 65,536</span></span>
          <textarea value={pluginManifestDraft} onChange={(event) => setPluginManifestDraft(event.target.value)} rows={7} maxLength={65536} spellCheck={false} placeholder={'{\n  "manifest_schema_version": 1,\n  "id": "com.example.research",\n  "name": "Example research",\n  "version": "1.0.0",\n  "description": "A declarative plugin",\n  "tools": [{ "name": "search", "description": "Search data", "scopes": ["read"] }]\n}'} required />
        </label>
        <div className="integration-form-actions">
          <button type="submit" className="button secondary-button" disabled={pluginSaving || !pluginManifestDraft.trim()}><Plus size={15} /> {pluginSaving ? "Registering…" : "Validate and register"}</button>
          <button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={pluginSaving || loading}>Refresh manifests</button>
        </div>
      </form>
      <div className="surface-divider" />
      {pluginRegistry ? pluginRegistry.manifests.length ? <>
        <div className="field">
          <span className="field-label-row"><span>Registered plugin</span><span className="quiet-note">{pluginRegistry.manifests.length} / {pluginRegistry.maximum_manifests}</span></span>
          <select aria-label="Registered plugin manifest" value={selectedPluginId} onChange={(event) => selectPlugin(pluginRegistry.manifests.find((record) => record.manifest.id === event.target.value))}>
            {pluginRegistry.manifests.map((record) => <option key={record.manifest.id} value={record.manifest.id}>{record.manifest.name} · {record.manifest.version}</option>)}
          </select>
        </div>
        {(() => {
          const selected = pluginRegistry.manifests.find((record) => record.manifest.id === selectedPluginId);
          if (!selected) return null;
          return <>
            <div className="field-label-row">
              <b>{selected.manifest.id} · {selected.manifest.version}</b>
              <StatusPill tone={selected.permission_status === "granted" ? "success" : selected.permission_status === "stale_manifest" ? "warning" : "danger"}>{selected.permission_status.replaceAll("_", " ").toUpperCase()}</StatusPill>
            </div>
            <p className="quiet-note">{selected.manifest.description}</p>
            <p className="quiet-note">Manifest SHA-256: <code>{selected.sha256}</code></p>
            {selected.permission_status === "stale_manifest" && <InlineAlert tone="warning" role="alert">This manifest has changed since its previous grant. All old permissions are denied; review and save a new grant against the current hash.</InlineAlert>}
            <div className="permission-list">
              {selected.manifest.tools.map((tool) => <div className="permission-row" key={tool.name}>
                <span><b>{tool.name}</b><small>{tool.description}</small>
                  <span className="integration-form-actions">{tool.scopes.map((scope) => <label className="quiet-note" key={scope}>
                    <input type="checkbox" checked={(pluginGrantDraft[tool.name] || []).includes(scope)} onChange={(event) => togglePluginScope(tool.name, scope, event.target.checked)} disabled={pluginSaving} /> {scope}
                  </label>)}</span>
                </span>
              </div>)}
            </div>
            <div className="integration-form-actions">
              <button type="button" className="button primary-button" onClick={() => void savePluginGrant()} disabled={pluginSaving || !Object.values(pluginGrantDraft).some((scopes) => scopes.length > 0)}>{pluginSaving ? "Saving…" : "Save scoped grants"}</button>
              <button type="button" className="button secondary-button" onClick={() => void revokePluginGrant()} disabled={pluginSaving || selected.permission_status === "default_deny"}>Revoke all grants</button>
            </div>
          </>;
        })()}
      </> : <EmptyState icon={ShieldCheck} title="No plugin manifests registered" description="Paste a declarative schema-v1 manifest above. Every new plugin starts with all tool access denied." /> : <div className="loading-state" role="status">Loading plugin manifest registry…</div>}
      <Callout tone="warning" title="Manifests are not executable plugins">{pluginRegistry?.execution_note || "AXIOM does not load plugin code, run manifest commands, or treat manifest registration as permission approval."} Permission grants are metadata for a future isolated runtime; they do not start an external process or invoke a plugin in this release.</Callout>
    </Surface>
    <div className="two-column-grid mcp-layout">
      <Surface title="Tool permissions" eyebrow="BACKEND-ENFORCED">
        {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
        {loading || !policy ? <div className="loading-state" role="status">Loading local MCP policy…</div> : <>
          <label className="field"><span className="field-label-row"><span>Edit profile</span><StatusPill tone={selectedProfile === activeProfile ? "success" : "neutral"}>{selectedProfile === activeProfile ? "ACTIVE" : "INACTIVE"}</StatusPill></span><select value={selectedProfile} onChange={(event) => selectProfile(event.target.value)}>{policy.profiles.map((profile) => <option key={profile.name} value={profile.name}>{profile.name}</option>)}</select></label>
          <div className="permission-list">{policy.tools.map((tool) => <label className="permission-row" key={tool.name}>
            <span><b>{tool.name}</b><small>{tool.description}{tool.name === "axiom_dataset_clean" ? " · writes a cleaned copy" : tool.name === "axiom_supercompress" ? " · may contact an external service" : ""}</small></span>
            <input type="checkbox" checked={allowedTools.includes(tool.name)} onChange={(event) => toggleTool(tool.name, event.target.checked)} aria-label={`Allow ${tool.name}`} />
          </label>)}</div>
          <div className="integration-form-actions"><button type="button" className="button secondary-button" onClick={() => void activateProfile()} disabled={saving || selectedProfile === activeProfile}>Use this profile</button><button type="button" className="button primary-button" onClick={() => void savePermissions()} disabled={saving}>{saving ? "Saving…" : "Save permissions"}</button></div>
        </>}
      </Surface>
      <Surface title="Profiles" eyebrow="LOCAL POLICY">
        <form className="profile-create-form" onSubmit={(event) => void createProfile(event)}>
          <label className="field"><span className="field-label-row"><span>New profile name</span></span><input value={newProfileName} onChange={(event) => setNewProfileName(event.target.value)} minLength={1} maxLength={48} pattern="[A-Za-z0-9_-]+" placeholder="research-agent" required /></label>
          <button type="submit" className="button secondary-button" disabled={saving || !newProfileName.trim() || profileNameExists}><Plus size={15} /> Create denied-by-default</button>
        </form>
        <div className="surface-divider" />
        <Callout tone="warning" title="Enforced by the MCP backend">Changing a checkbox only changes the selected profile after saving. The MCP tool handler reads the active profile for every call; the GUI does not execute tools.</Callout>
        <p className="quiet-note">Use `axiom mcp permissions` to inspect grants, `axiom mcp allow &lt;tool&gt;` to grant a tool, or `axiom mcp profile use &lt;name&gt;` to select a profile.</p>
      </Surface>
    </div>
  </FeaturePage>;
}

function Diagnostics({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [scanState, setScanState] = useState<"idle" | "scanning" | "failed">("scanning");
  const [health, setHealth] = useState<{ online: boolean; version?: string } | null>(null);
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [modelCount, setModelCount] = useState<number | null>(null);
  const [datasetCount, setDatasetCount] = useState<number | null>(null);
  const [workspaceDiagnostics, setWorkspaceDiagnostics] = useState<WorkspaceDiagnostics | null>(null);
  const [securityAudit, setSecurityAudit] = useState<SecurityAudit | null>(null);
  const [securityEvents, setSecurityEvents] = useState<SecurityEventPage | null>(null);
  const [reviewerLabel, setReviewerLabel] = useState("");
  const [securityEventsBusy, setSecurityEventsBusy] = useState(false);
  const [bundleBusy, setBundleBusy] = useState(false);
  const [workspaceBackupBusy, setWorkspaceBackupBusy] = useState(false);
  const [workspaceRestoreBusy, setWorkspaceRestoreBusy] = useState(false);
  const [workspaceBackupFile, setWorkspaceBackupFile] = useState<File | null>(null);
  const [workspaceRestoreName, setWorkspaceRestoreName] = useState("Restored workspace");
  const [workspaceRestoreNotice, setWorkspaceRestoreNotice] = useState<string | null>(null);
  const [frontendErrors, setFrontendErrors] = useState(() => getFrontendErrorReport().events);
  const [frontendReportBusy, setFrontendReportBusy] = useState(false);
  const [supplyChainBusy, setSupplyChainBusy] = useState(false);

  useEffect(() => {
    const refreshFrontendErrors = () => setFrontendErrors(getFrontendErrorReport().events);
    window.addEventListener(FRONTEND_ERROR_EVENT, refreshFrontendErrors);
    return () => window.removeEventListener(FRONTEND_ERROR_EVENT, refreshFrontendErrors);
  }, []);

  const exportFrontendErrors = () => {
    setFrontendReportBusy(true);
    try {
      const report = getFrontendErrorReport();
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      downloadBlob(blob, "axiom-frontend-error-report.json");
      onNotify("Redacted frontend error report downloaded. Review it before sharing.", "success");
    } catch {
      onNotify("Frontend error report could not be exported.", "warning");
    } finally {
      setFrontendReportBusy(false);
    }
  };


  const exportSoftwareBillOfMaterials = async () => {
    setSupplyChainBusy(true);
    try {
      const report = await axiomApi.securitySoftwareBillOfMaterials();
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/spdx+json" });
      downloadBlob(blob, "axiom-installed-environment.spdx.json");
      onNotify("SPDX 2.3 SBOM exported · " + report.packages.length + " package(s). No package code was executed.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Software bill of materials could not be exported.", "warning");
    } finally {
      setSupplyChainBusy(false);
    }
  };

  const scanDependencyVulnerabilities = async () => {
    const authorized = window.confirm(
      "Run pip-audit against the active Python environment? This explicit scan may contact external package vulnerability advisory services. AXIOM will not send arbitrary environment variables or API tokens to the scanner."
    );
    if (!authorized) return;
    setSupplyChainBusy(true);
    try {
      const report: DependencyVulnerabilityReport = await axiomApi.scanDependencyVulnerabilities(true, 90);
      downloadBlob(
        new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
        "axiom-dependency-vulnerability-report.json",
      );
      if (report.status !== "complete") {
        onNotify(report.message || "Dependency scanner did not produce a complete vulnerability result.", "warning");
      } else if (report.vulnerability_count > 0) {
        onNotify("Dependency scan found " + report.vulnerability_count + " advisory finding(s) across " + report.vulnerable_dependency_count + " package(s). Review the downloaded report.", "warning");
      } else {
        onNotify("Dependency scan completed: no known findings in " + report.dependency_count + " audited package(s). This is not a guarantee of safety.", "success");
      }
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Dependency vulnerability scan could not be completed.", "warning");
    } finally {
      setSupplyChainBusy(false);
    }
  };

  const clearFrontendErrorsFromView = () => {
    clearFrontendErrorReport();
    setFrontendErrors([]);
  };

  const downloadWorkspaceBackup = async () => {
    if (!window.confirm(
      "Create a full workspace backup? The ZIP can contain project configuration, .axiom metadata, credentials or tokens stored in workspace files, datasets, local models, and generated artifacts. Store it securely and do not share it without inspecting its contents."
    )) return;
    setWorkspaceBackupBusy(true);
    try {
      const rememberedId = window.localStorage.getItem("axiom-active-workspace");
      const catalog = await axiomApi.workspaces();
      const selected = catalog.workspaces.find((workspace) => workspace.id === rememberedId)
        || catalog.workspaces.find((workspace) => workspace.id === catalog.active_workspace_id);
      if (!selected) throw new Error("The active workspace could not be identified.");
      const link = document.createElement("a");
      link.href = axiomApi.workspaceBackupUrl(selected.id);
      link.download = "axiom-workspace-backup.zip";
      link.rel = "noopener";
      document.body.appendChild(link);
      link.click();
      link.remove();
      onNotify(`Full backup requested for ${selected.name}. The browser will save the ZIP; protect it as sensitive data.`, "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Workspace backup could not be started.", "warning");
    } finally {
      setWorkspaceBackupBusy(false);
    }
  };

  const restoreWorkspaceBackup = async () => {
    if (!workspaceBackupFile) {
      onNotify("Choose an AXIOM workspace backup ZIP first.", "warning");
      return;
    }
    const name = workspaceRestoreName.trim();
    if (!name || name.length > 64) {
      onNotify("Enter a new workspace name between 1 and 64 characters.", "warning");
      return;
    }
    if (!window.confirm(
      `Restore "${workspaceBackupFile.name}" as a new workspace named "${name}"? The archive can contain credentials, project configuration, datasets and model weights. AXIOM verifies paths and checksums before registration. Your current workspace will not be overwritten.`
    )) return;
    setWorkspaceRestoreBusy(true);
    setWorkspaceRestoreNotice(null);
    try {
      const result = await axiomApi.restoreWorkspaceBackup(workspaceBackupFile, name);
      const message = `Restored ${result.backup.file_count.toLocaleString()} file(s) into new workspace "${result.workspace.name}". Your current workspace remains active.`;
      setWorkspaceBackupFile(null);
      setWorkspaceRestoreNotice(message);
      window.dispatchEvent(new CustomEvent("axiom:workspaces-changed"));
      onNotify(message, "success");
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Workspace backup could not be restored.";
      setWorkspaceRestoreNotice(`Restore failed: ${message}`);
      onNotify(message, "warning");
    } finally {
      setWorkspaceRestoreBusy(false);
    }
  };

  const downloadBundle = async () => {
    setBundleBusy(true);
    try {
      const blob = await axiomApi.downloadSupportBundle();
      downloadBlob(blob, "axiom-support-bundle.zip");
      onNotify("Privacy-safe support bundle downloaded. Review it before sharing.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Could not download the support bundle.", "warning");
    } finally {
      setBundleBusy(false);
    }
  };

  const runScan = async (announceFailures = false) => {
    setScanState("scanning");
    const [healthResult, hardwareResult, modelResult, datasetResult, workspaceDiagnosticsResult, securityAuditResult, securityEventsResult] = await Promise.allSettled([
      axiomApi.health(),
      axiomApi.optimizationHardware(),
      axiomApi.models(),
      axiomApi.datasets(),
      axiomApi.workspaceDiagnostics(),
      axiomApi.securityAudit(),
      axiomApi.securityEvents(),
    ]);
    const failures: string[] = [];
    if (healthResult.status === "fulfilled") setHealth({ online: healthResult.value.status === "ok", version: healthResult.value.version });
    else { setHealth({ online: false }); failures.push("API health"); }
    if (hardwareResult.status === "fulfilled") setHardware(hardwareResult.value);
    else { setHardware(null); failures.push("hardware"); }
    if (modelResult.status === "fulfilled") setModelCount(modelResult.value.length);
    else { setModelCount(null); failures.push("model registry"); }
    if (datasetResult.status === "fulfilled") setDatasetCount(datasetResult.value.length);
    else { setDatasetCount(null); failures.push("dataset inventory"); }
    if (workspaceDiagnosticsResult.status === "fulfilled") setWorkspaceDiagnostics(workspaceDiagnosticsResult.value);
    else { setWorkspaceDiagnostics(null); failures.push("workspace diagnostics"); }
    if (securityAuditResult.status === "fulfilled") setSecurityAudit(securityAuditResult.value);
    else { setSecurityAudit(null); failures.push("security audit"); }
    if (securityEventsResult.status === "fulfilled") setSecurityEvents(securityEventsResult.value);
    else { setSecurityEvents(null); failures.push("security event journal"); }
    setScanState(failures.length ? "failed" : "idle");
    // The initial background scan updates the page status but must not replace
    // a more important action result (for example, a successful workspace
    // restore) with a delayed warning toast. Only an explicit user-requested
    // scan announces its failures.
    if (announceFailures && failures.length) {
      onNotify(`Some diagnostics could not complete: ${failures.join(", ")}.`, "warning");
    }
  };

  const refreshSecurityEvents = async () => {
    try {
      setSecurityEvents(await axiomApi.securityEvents());
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Security event journal could not be refreshed.", "warning");
    }
  };

  const exportSecurityEvents = async () => {
    setSecurityEventsBusy(true);
    try {
      const report = await axiomApi.exportSecurityEvents();
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      downloadBlob(blob, "axiom-security-events.json");
      onNotify("Redacted security event journal exported. Review it before sharing.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Security event journal could not be exported.", "warning");
    } finally {
      setSecurityEventsBusy(false);
    }
  };

  const verifySecurityEvents = async () => {
    setSecurityEventsBusy(true);
    try {
      const report = await axiomApi.verifySecurityEvents();
      await refreshSecurityEvents();
      onNotify(report.valid ? `Security event chain verified · ${report.event_count} events.` : "Security event chain verification failed.", report.valid ? "success" : "warning");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Security event chain could not be verified.", "warning");
    } finally {
      setSecurityEventsBusy(false);
    }
  };

  const reviewSecurityEvent = async (eventId: string) => {
    const label = reviewerLabel.trim();
    if (label.length < 2 || label.length > 48 || !/^[A-Za-z0-9][A-Za-z0-9 ._-]{1,47}$/.test(label)) {
      onNotify("Enter a 2–48 character reviewer label using letters, numbers, spaces, dots, underscores or hyphens.", "warning");
      return;
    }
    setSecurityEventsBusy(true);
    try {
      const result = await axiomApi.reviewSecurityEvent(eventId, label);
      await refreshSecurityEvents();
      onNotify(result.already_reviewed ? "This event already has a review acknowledgement." : "Review acknowledgement recorded. The reviewer label is self-attested, not verified.", "success");
    } catch (cause) {
      onNotify(cause instanceof Error ? cause.message : "Security event review could not be recorded.", "warning");
    } finally {
      setSecurityEventsBusy(false);
    }
  };

  useEffect(() => { void runScan(); }, []);
  const connected = health?.online === true;
  const headline = scanState === "scanning" ? "Checking local services…" : connected ? "Workspace checks complete" : "Backend unavailable";
  const systemDescription = hardware ? `${hardware.cpu_name} · ${hardware.ram_gb ?? "Unknown"} GB RAM · ${hardware.gpu_name || "No GPU reported"}` : "Hardware details unavailable";

  return <FeaturePage page="diagnostics" actions={<>
    <button type="button" className="button secondary-button" onClick={() => void downloadBundle()} disabled={bundleBusy}><ArrowDownToLine size={16} /> {bundleBusy ? "Preparing bundle…" : "Download support bundle"}</button>
    <button type="button" className="button secondary-button" onClick={() => void exportSoftwareBillOfMaterials()} disabled={supplyChainBusy}><ArrowDownToLine size={16} /> Export SPDX SBOM</button>
    <button type="button" className="button secondary-button" onClick={() => void scanDependencyVulnerabilities()} disabled={supplyChainBusy}>{supplyChainBusy ? "Checking dependencies…" : "Scan dependencies (network)"}</button>
    <button type="button" className="button primary-button" onClick={() => void runScan(true)} disabled={scanState === "scanning"}><Wrench size={16} /> {scanState === "scanning" ? "Scanning…" : "Run diagnostics"}</button>
  </>}>
    <div className="diagnostic-hero"><div><p className="eyebrow">WORKSPACE READINESS</p><strong>{headline}</strong><p>{systemDescription}{health?.version ? ` · AXIOM ${health.version}` : ""}</p></div><div className={`diagnostic-ring ${scanState === "failed" ? "blocked" : scanState}`}><span>{scanState === "scanning" ? "…" : connected ? "OK" : "N/A"}</span></div></div>
    <Surface title="Full workspace backup and restore" eyebrow="CHECKSUM-VERIFIED / NEW WORKSPACE">
      <p className="quiet-note">Unlike a support bundle or metadata-only export, a full backup includes regular project files, .axiom registries, datasets, local model weights and generated workspace artifacts. It may therefore contain credentials or private data saved in workspace files. Excluded: virtual environments, dependency caches, symlinks and special filesystem entries. Archives are not encrypted by AXIOM; protect the ZIP with your own secure storage.</p>
      <div className="integration-form-actions">
        <button type="button" className="button secondary-button" onClick={() => void downloadWorkspaceBackup()} disabled={workspaceBackupBusy}>
          <ArrowDownToLine size={15} /> {workspaceBackupBusy ? "Preparing backup…" : "Download full workspace backup"}
        </button>
      </div>
      <div className="surface-divider" />
      <form className="profile-create-form" onSubmit={(event) => { event.preventDefault(); void restoreWorkspaceBackup(); }}>
        <label className="field">
          <span className="field-label-row"><span>Backup archive (.zip)</span></span>
          <input
            type="file"
            accept=".zip,application/zip,application/octet-stream"
            onChange={(event) => setWorkspaceBackupFile(event.target.files?.[0] ?? null)}
            disabled={workspaceRestoreBusy}
          />
          {workspaceBackupFile && <small className="quiet-note">{workspaceBackupFile.name} · {formatBytes(workspaceBackupFile.size)}</small>}
        </label>
        <label className="field">
          <span className="field-label-row"><span>Name for restored workspace</span></span>
          <input value={workspaceRestoreName} onChange={(event) => setWorkspaceRestoreName(event.target.value)} minLength={1} maxLength={64} required disabled={workspaceRestoreBusy} />
        </label>
        <div className="integration-form-actions">
          <button type="submit" className="button primary-button" disabled={workspaceRestoreBusy || !workspaceBackupFile || !workspaceRestoreName.trim()}>
            <Upload size={15} /> {workspaceRestoreBusy ? "Verifying and restoring…" : "Verify and restore as new workspace"}
          </button>
        </div>
      </form>
      {workspaceRestoreNotice && (
        <div className="workspace-restore-result" role="status" aria-live="polite">
          {workspaceRestoreNotice}
        </div>
      )}
      <Callout tone="warning" title="Restore never overwrites the current workspace">
        AXIOM verifies the archive manifest, per-file SHA-256 checksums, sizes and safe paths, then extracts into a private staging directory. Only after the complete restore succeeds is a separate managed workspace registered. The active workspace and its files remain unchanged.
      </Callout>
    </Surface>
    <div className="diag-list">
      <DiagnosticRow icon={connected ? CircleCheck : TriangleAlert} title="AXIOM API" detail={connected ? `Health endpoint responded${health?.version ? ` · version ${health.version}` : ""}.` : scanState === "scanning" ? "Waiting for the local API response." : "Health endpoint did not respond."} state={connected ? "PASS" : scanState === "scanning" ? "CHECKING" : "FAILED"} tone={connected ? "success" : scanState === "scanning" ? "neutral" : "warning"} />
      <DiagnosticRow icon={hardware ? CircleCheck : TriangleAlert} title="Hardware detection" detail={hardware ? `${hardware.cpu_name} · ${hardware.ram_gb ?? "Unknown"} GB RAM · ${hardware.gpu_name}` : "No hardware snapshot is available."} state={hardware ? "PASS" : scanState === "scanning" ? "CHECKING" : "FAILED"} tone={hardware ? "success" : scanState === "scanning" ? "neutral" : "warning"} />
      <DiagnosticRow icon={modelCount !== null ? CircleCheck : TriangleAlert} title="Model registry" detail={modelCount === null ? "Registry endpoint unavailable." : `${modelCount} model${modelCount === 1 ? "" : "s"} registered.`} state={modelCount === null ? "FAILED" : "PASS"} tone={modelCount === null ? "warning" : "success"} />
      <DiagnosticRow icon={datasetCount !== null ? CircleCheck : TriangleAlert} title="Dataset inventory" detail={datasetCount === null ? "Dataset endpoint unavailable." : `${datasetCount} JSONL file${datasetCount === 1 ? "" : "s"} found in data/.`} state={datasetCount === null ? "FAILED" : "PASS"} tone={datasetCount === null ? "warning" : "success"} />
    </div>
    <Surface
      title="Frontend error report"
      eyebrow="LOCAL / REDACTED / NO UPLOAD"
      action={<StatusPill tone={frontendErrors.length ? "warning" : "success"}>{frontendErrors.length}/50 EVENTS</StatusPill>}
    >
      <p className="quiet-note">This browser-profile report is held in memory and capped at 50 events. It contains only timestamps, allowlisted source/category/error names, a workspace page ID, and HTTP status codes. Raw messages, stack traces, URLs, request IDs, headers, request bodies, prompts, dataset values, credentials, and environment values are never included. Nothing is uploaded automatically.</p>
      <div className="integration-form-actions">
        <button type="button" className="button secondary-button" onClick={exportFrontendErrors} disabled={!frontendErrors.length || frontendReportBusy}>
          <ArrowDownToLine size={15} /> {frontendReportBusy ? "Preparing report…" : "Download redacted report"}
        </button>
        <button type="button" className="button secondary-button" onClick={clearFrontendErrorsFromView} disabled={!frontendErrors.length}>
          Clear in-memory report
        </button>
      </div>
      {frontendErrors.length
        ? <DataTable<FrontendErrorEntry>
            caption="Redacted frontend error events"
            rows={[...frontendErrors].reverse()}
            rowKey={(entry) => String(entry.id)}
            columns={[
              { key: "occurred_at", header: "Time", render: (entry) => entry.occurred_at },
              { key: "source", header: "Source", render: (entry) => entry.source },
              { key: "category", header: "Category", render: (entry) => entry.category },
              { key: "error_name", header: "Error type", render: (entry) => entry.error_name },
              { key: "page", header: "Page", render: (entry) => entry.page },
              { key: "http_status", header: "HTTP", render: (entry) => entry.http_status ?? "—" },
            ]}
          />
        : <EmptyState icon={CircleCheck} title="No frontend errors recorded" description="Runtime errors and failed API requests will appear here as redacted metadata. Messages and data values are not collected." />
      }
    </Surface>
    {workspaceDiagnostics && <Surface title="Workspace checks" eyebrow="READ-ONLY BACKEND DIAGNOSTICS" action={<StatusPill tone={workspaceDiagnostics.status === "pass" ? "success" : workspaceDiagnostics.status === "fail" ? "danger" : "warning"}>{workspaceDiagnostics.status.toUpperCase()}</StatusPill>}>
      <p className="quiet-note">{workspaceDiagnostics.summary.passed} passed · {workspaceDiagnostics.summary.warnings} warning(s) · {workspaceDiagnostics.summary.failed} failed. Checks are read-only; no repair actions are run automatically.</p>
      <div className="diag-list">{workspaceDiagnostics.checks.map((check) => {
        const tone: Tone = check.status === "pass" ? "success" : check.status === "fail" ? "danger" : check.status === "warn" ? "warning" : "neutral";
        const Icon = check.status === "pass" ? CircleCheck : check.status === "fail" ? CircleAlert : TriangleAlert;
        return <DiagnosticRow key={check.id} icon={Icon} title={check.title} detail={`${check.detail}${check.remediation ? ` Next: ${check.remediation}` : ""}`} state={check.status.toUpperCase()} tone={tone} />;
      })}</div>
    </Surface>}
    {securityEvents && <Surface
      title="Security event journal"
      eyebrow="LOCAL / REDACTED / HASH-CHAINED"
      action={<StatusPill tone={securityEvents.integrity.valid ? "success" : "danger"}>{securityEvents.integrity.valid ? "INTEGRITY VALID" : "INTEGRITY FAILED"}</StatusPill>}
    >
      <p className="quiet-note">
        {securityEvents.total} security action(s) retained · {securityEvents.integrity.event_count} chain record(s) · capacity {securityEvents.integrity.event_count}/{securityEvents.integrity.max_events}.
        The journal records allowlisted MCP permission/profile changes only. It never stores credential values, prompts, commands or arbitrary event text.
      </p>
      <p className="quiet-note">
        Reviewer labels are self-attested and are not authenticated identities. The SHA-256 chain detects partial edits or deletion, but a privileged local user who can rewrite the entire journal can recompute it. Export records to separately controlled storage for independent retention.
      </p>
      <div className="integration-form-actions">
        <button type="button" className="button secondary-button" onClick={() => void refreshSecurityEvents()} disabled={securityEventsBusy}>
          <RefreshCcw size={15} /> Refresh
        </button>
        <button type="button" className="button secondary-button" onClick={() => void verifySecurityEvents()} disabled={securityEventsBusy}>
          <ShieldCheck size={15} /> Verify chain
        </button>
        <button type="button" className="button secondary-button" onClick={() => void exportSecurityEvents()} disabled={securityEventsBusy}>
          <ArrowDownToLine size={15} /> {securityEventsBusy ? "Working…" : "Export redacted JSON"}
        </button>
      </div>
      <div className="settings-field" style={{ maxWidth: 420 }}>
        <Field label="Reviewer label" htmlFor="security-event-reviewer" hint="Self-attested label only; it does not authenticate an administrator.">
          <input
            id="security-event-reviewer"
            value={reviewerLabel}
            maxLength={48}
            autoComplete="off"
            onChange={(event) => setReviewerLabel(event.target.value)}
            placeholder="e.g. Security Admin"
          />
        </Field>
      </div>
      {securityEvents.events.length ? <DataTable<SecurityEventListItem>
        caption="Recent security events and review acknowledgements"
        rows={securityEvents.events}
        rowKey={(event) => event.event_id}
        columns={[
          { key: "occurred_at", header: "Time", render: (event) => new Date(event.occurred_at).toLocaleString() },
          { key: "summary", header: "Action", render: (event) => event.summary },
          { key: "decision", header: "Tool decision", render: (event) => event.event_type === "mcp.tool.decision"
            ? `${event.decision?.toUpperCase()} · ${event.tool_name} · ${event.profile_name} · ${event.reason}`
            : "—" },
          { key: "arguments", header: "Redacted arguments", render: (event) => {
            const names = Object.keys(event.arguments ?? {});
            return names.length ? names.map((name) => `${name}=[REDACTED]`).join(", ") : "—";
          } },
          { key: "review", header: "Review", render: (event) => event.reviewed
            ? `Reviewed by ${event.reviewer_label} · self-attested`
            : <button type="button" className="button secondary-button" onClick={() => void reviewSecurityEvent(event.event_id)} disabled={securityEventsBusy || !reviewerLabel.trim()}>Mark reviewed</button> },
        ]}
      /> : <EmptyState icon={ShieldCheck} title="No security events recorded" description="MCP profile and permission changes will appear here as redacted action metadata." />}
      {securityEvents.integrity.capacity_reached && <Callout tone="warning" title="Security journal full">New events are refused at capacity rather than silently rotating or deleting audit history. Export and archive the journal separately.</Callout>}
    </Surface>}
    {securityAudit && <Surface title="Security posture" eyebrow="READ-ONLY / CREDENTIAL VALUES WITHHELD" action={<StatusPill tone={securityAudit.status === "pass" ? "success" : securityAudit.status === "fail" ? "danger" : "warning"}>{securityAudit.status.toUpperCase()}</StatusPill>}>
      <p className="quiet-note">{securityAudit.summary.passed} passed · {securityAudit.summary.warnings} warning(s) · {securityAudit.summary.failed} failed. API scope tokens {securityAudit.summary.api_scope_tokens_enabled ? "are configured" : "are not enabled"}. No credential values are returned.</p>
      <p className="quiet-note">The audit checks AXIOM workspace permissions, MCP grants, API token configuration, CORS origins, and AXIOM launch defaults. It does not scan operating-system listeners or externally managed servers.</p>
      <div className="diag-list">{securityAudit.checks.map((check) => {
        const tone: Tone = check.status === "pass" ? "success" : check.status === "fail" ? "danger" : check.status === "warn" ? "warning" : "neutral";
        const Icon = check.status === "pass" ? CircleCheck : check.status === "fail" ? CircleAlert : TriangleAlert;
        return <DiagnosticRow key={check.id} icon={Icon} title={check.title} detail={`${check.detail}${check.remediation ? ` Next: ${check.remediation}` : ""}`} state={check.status.toUpperCase()} tone={tone} />;
      })}</div>
    </Surface>}
    <Surface title="Software supply chain" eyebrow="LOCAL SBOM / EXPLICIT ONLINE AUDIT">
      <p className="quiet-note">Export an SPDX 2.3 software bill of materials for installed Python distributions. This reads package metadata only, does not execute packages, and does not contact a network service.</p>
      <p className="quiet-note">The optional dependency vulnerability scan uses pip-audit and online advisory sources only after you select Scan dependencies and confirm the network request. If pip-audit is unavailable or the scan times out, AXIOM reports that no complete vulnerability conclusion was produced; an unavailable scanner is never described as a clean scan.</p>
      <div className="integration-form-actions">
        <button type="button" className="button secondary-button" onClick={() => void exportSoftwareBillOfMaterials()} disabled={supplyChainBusy}><ArrowDownToLine size={15} /> Export SPDX 2.3 SBOM</button>
        <button type="button" className="button secondary-button" onClick={() => void scanDependencyVulnerabilities()} disabled={supplyChainBusy}>{supplyChainBusy ? "Checking dependencies…" : "Scan dependencies (network)"}</button>
      </div>
    </Surface>
    {!connected && scanState !== "scanning" && <Callout tone="warning" title="Start the local API">Open the AXIOM UI launcher or start the FastAPI service, then scan again.</Callout>}
  </FeaturePage>;
}

function ModulesPage({ setPage }: { setPage: (page: Page) => void }) {
  const [query, setQuery] = useState("");
  const [copiedCommand, setCopiedCommand] = useState("");
  type Entry = {
    id: string;
    title: string;
    description: string;
    scope: string;
    availability: string;
    tone: Tone;
    icon: LucideIcon;
    page?: Page;
    command?: string;
    href?: string;
  };
  const entries: Entry[] = [
    { id: "dashboard", title: "Control center", description: "Workspace overview, recent events, and entry points to major product surfaces.", scope: "Workspace", availability: "GUI", tone: "success", icon: LayoutDashboard, page: "dashboard" },
    { id: "optimizer", title: "Agent Optimizer", description: "Questionnaire-driven workload sizing, hardware-aware recommendations, and optimization plans.", scope: "Optimization", availability: "GUI", tone: "success", icon: Zap, page: "optimizer" },
    { id: "quantizer", title: "Quantization Lab", description: "Compare quantization choices and review estimated memory fit before runtime work.", scope: "Optimization", availability: "GUI", tone: "success", icon: SlidersHorizontal, page: "quantizer" },
    { id: "models", title: "Model registry and inspection", description: "Discover local folders, inspect metadata, register entries, manage tags/favorites, and import/export registry data.", scope: "Model engineering", availability: "GUI + CLI", tone: "success", icon: BrainCircuit, page: "models", command: "axiom model --help" },
    { id: "datasets", title: "Dataset engineering and quality", description: "Inspect and validate JSONL, profile schema and duplicates, compare datasets, preview cleaning, and review manifests/privacy checks.", scope: "Data engineering", availability: "GUI + CLI", tone: "success", icon: Database, page: "datasets", command: "axiom dataset --help" },
    { id: "training", title: "Training planner and experiments", description: "Estimate hardware-aware plans and manage saved plan snapshots. Training execution is not implied by a plan.", scope: "Planning", availability: "Planning + local LoRA", tone: "warning", icon: Hammer, page: "training", command: "axiom train --help" },
    { id: "workflows", title: "Workflow builder", description: "Create and validate graph designs, use templates, inspect revisions, duplicate designs, and run planning-only dry-runs.", scope: "Orchestration", availability: "Design only", tone: "warning", icon: GitBranch, page: "workflows", command: "axiom workflow --help" },
    { id: "evaluation", title: "Offline evaluation and regressions", description: "Score already-produced predictions, compare baselines, and review evaluation reports without model inference.", scope: "Quality gates", availability: "GUI + CLI", tone: "success", icon: CircleGauge, page: "evaluation", command: "axiom evaluation --help" },
    { id: "runtime", title: "Runtime and local inference", description: "Run AXIOM-native Llama/Mistral/Qwen2 inference from compatible local safetensors checkpoints or use the separately configured Ollama connector.", scope: "Operations", availability: "Native inference + optional connector", tone: "success", icon: RadioTower, page: "runtime", command: "axiom engine --help" },
    { id: "mcp", title: "MCP tools and permission profiles", description: "Inspect tool policy, named profiles, and supported local MCP surfaces. Tools remain deny-by-default until configured.", scope: "Integrations", availability: "GUI + CLI", tone: "success", icon: Network, page: "mcp", command: "axiom mcp --help" },
    { id: "diagnostics", title: "Diagnostics and support", description: "Check API and machine connectivity and access workspace warnings and support actions that are enabled.", scope: "Operations", availability: "GUI", tone: "success", icon: Wrench, page: "diagnostics", command: "axiom doctor --help" },
    { id: "api-playground", title: "API Playground", description: "Inspect a bounded allowlist of read-only HTTP endpoints and copy JSON responses.", scope: "Developer API", availability: "GUI · GET only", tone: "success", icon: Network, page: "api-playground" },
    { id: "agent-profiles", title: "Agent task profiles", description: "Version descriptive task labels without changing MCP grants or execution permissions.", scope: "Agent engineering", availability: "GUI + CLI metadata", tone: "success", icon: ShieldCheck, page: "agent-profiles", command: "axiom agent-profile --help" },
    { id: "prompt-studio", title: "Prompt Studio", description: "Manage typed prompt templates, safe rendering, and immutable revisions.", scope: "Applied AI", availability: "GUI + API + CLI", tone: "success", icon: FileCode2, page: "prompt-studio", command: "axiom prompt --help" },
    { id: "logs", title: "Workspace event stream", description: "Filter recent workspace actions; this is not a claim of full OS or process telemetry.", scope: "Observability", availability: "GUI", tone: "success", icon: TerminalSquare, page: "logs" },
    { id: "settings", title: "Preferences and local security", description: "Manage available GUI preferences and administrator-session settings.", scope: "System", availability: "GUI", tone: "success", icon: Settings, page: "settings" },
    { id: "tools", title: "Developer tool catalog", description: "Discover supported external developer tools and review setup plans before explicit installs.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: Wrench, command: "axiom tools --help" },
    { id: "integrations", title: "Agent integration adapters", description: "Inspect configured local agent integration families without assuming a provider account is authenticated.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: Network, command: "axiom integration --help" },
    { id: "headroom", title: "Headroom context proxy integration", description: "Check the optional Headroom integration or its separate status/doctor commands; AXIOM does not silently start the proxy.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: Network, command: "axiom headroom status" },
    { id: "supercompress", title: "SuperCompress context utilities", description: "Review local context-compression commands. External endpoints or model calls require explicit configuration.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: SlidersHorizontal, command: "axiom supercompress --help" },
    { id: "ai-features", title: "AI helper commands and policy audit", description: "Access AI planning, Hugging Face search, and model policy-audit command families.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: BrainCircuit, command: "axiom ai --help" },
    { id: "huggingface", title: "Hugging Face access", description: "Manage CLI authentication, inspect account state, and invoke metadata/download actions only when explicitly requested.", scope: "Model providers", availability: "CLI surface", tone: "neutral", icon: Database, command: "axiom hf --help" },
    { id: "hardware", title: "System and hardware inspection", description: "Inspect OS/CPU/RAM/GPU facts used by hardware-aware planning, with estimated fit kept distinct from benchmark results.", scope: "System information", availability: "CLI surface", tone: "neutral", icon: Cpu, command: "axiom system info" },
    { id: "cli-optimizer", title: "CLI optimizer", description: "Run or inspect the terminal optimizer workflows and optimizer-profile commands.", scope: "CLI extensions", availability: "CLI surface", tone: "neutral", icon: Zap, command: "axiom optimizer --help" },
    { id: "project", title: "Project and configuration tools", description: "Initialize and validate local project structure, inspect config mappings, and review environment summaries.", scope: "CLI foundations", availability: "CLI surface", tone: "neutral", icon: FileCode2, command: "axiom project --help" },
    { id: "session", title: "Interactive CLI session tools", description: "Inspect the local CLI session-command family; the browser deliberately does not launch shell processes.", scope: "CLI foundations", availability: "CLI surface", tone: "neutral", icon: TerminalSquare, command: "axiom session --help" },
    { id: "api", title: "HTTP API reference", description: "Open the running service's OpenAPI explorer to inspect the endpoints actually exposed by this build.", scope: "Developer API", availability: "API docs", tone: "neutral", icon: Network, href: "/api/docs" },
    { id: "roadmap", title: "Product roadmap", description: "Inspect delivery labels from ROADMAP.md, search backlog items, and check ID/status integrity.", scope: "Governance", availability: "Source audit", tone: "neutral", icon: FileCode2, page: "roadmap", command: "axiom roadmap audit --json" },
    { id: "updates", title: "Software updates", description: "Detect the installed delivery method, check stable or beta releases, and apply verified updates.", scope: "System", availability: "GUI + CLI", tone: "success", icon: ArrowDownToLine, page: "updates", command: "axiom update --check" },
  ];
  const queryTerms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const filtered = entries.filter((entry) => {
    const searchable = `${entry.title} ${entry.description} ${entry.scope} ${entry.availability} ${entry.command ?? ""}`.toLowerCase();
    return queryTerms.every((term) => searchable.includes(term));
  });
  const copyCommand = async (entry: Entry) => {
    if (!entry.command) return;
    try {
      await navigator.clipboard.writeText(entry.command);
      setCopiedCommand(entry.id);
    } catch {
      setCopiedCommand("");
    }
  };
  return <FeaturePage page="modules">
    <Surface title="Platform module directory" eyebrow="DISCOVER · OPEN · VERIFY" action={<StatusPill tone="neutral">{filtered.length} / {entries.length} modules</StatusPill>}>
      <p className="quiet-note">This directory maps product capabilities to their current entry points. “GUI” means a page exists; “CLI surface” means the current entry point is the terminal, not a fake in-browser executor. Planning-only and connection-dependent boundaries remain explicit.</p>
      <label className="event-filter"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search modules, capabilities, or commands" aria-label="Search AXIOM modules" /></label>
      <div className="module-list">
        {filtered.map((entry) => {
          const Icon = entry.icon;
          return <div className="module-row" key={entry.id} role="group" aria-label={entry.title}>
            <span className="module-icon"><Icon size={17} /></span>
            <span className="module-copy"><b>{entry.title}</b><small>{entry.description}</small><small>{entry.scope}{entry.command ? ` · ${entry.command}` : ""}</small></span>
            <StatusPill tone={entry.tone}>{entry.availability}</StatusPill>
            <span className="module-row-actions">
              {entry.page && <button type="button" className="button secondary-button" onClick={() => setPage(entry.page!)}>Open</button>}
              {entry.href && <a className="button secondary-button" href={entry.href} target="_blank" rel="noreferrer">Open API</a>}
              {entry.command && !entry.page && <button type="button" className="button secondary-button" onClick={() => void copyCommand(entry)}>{copiedCommand === entry.id ? "Copied" : "Copy command"}</button>}
            </span>
          </div>;
        })}
      </div>
      {filtered.length === 0 && <EmptyState icon={Search} title="No modules match" description="Try another capability name or command family." />}
    </Surface>
    <Callout tone="info" title="Feature boundaries are intentional">The directory improves discoverability; it does not mark planned roadmap items as implemented or create execution support that is not in the backend.</Callout>
  </FeaturePage>;
}

function RoadmapPage() {
  const [report, setReport] = useState<RoadmapAudit | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "open" | "implemented">("all");

  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      setReport(await axiomApi.roadmapAudit());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load the roadmap audit.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void refresh(); }, []);
  const normalizedQuery = query.trim().toLowerCase();
  const visibleItems = (report?.items ?? []).filter((item) => {
    const matchesQuery = !normalizedQuery || `${item.id} ${item.title} ${item.group} ${item.status_label}`.toLowerCase().includes(normalizedQuery);
    const matchesStatus = filter === "all" || (filter === "implemented" ? item.status === "implemented" : item.status !== "implemented");
    return matchesQuery && matchesStatus;
  });

  return <FeaturePage page="roadmap" actions={<button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCcw size={16} /> {loading ? "Auditing…" : "Refresh roadmap"}</button>}>
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {report && <div className="summary-grid">
      <SummaryCard icon={Check} label="Implemented" value={String(report.counts.implemented)} detail="Source roadmap marks these as tested" tone={report.counts.implemented === report.integrity.expected_items ? "success" : "neutral"} />
      <SummaryCard icon={Clock3} label="In progress" value={String(report.counts.in_progress)} detail="Validation or implementation remains" tone={report.counts.in_progress ? "warning" : "success"} />
      <SummaryCard icon={CircleAlert} label="Planned" value={String(report.counts.planned)} detail="Not marked as delivered" tone={report.counts.planned ? "warning" : "success"} />
      <SummaryCard icon={FileCode2} label="Scope integrity" value={report.integrity.ok ? `${report.total}/${report.integrity.expected_items}` : "REVIEW"} detail={report.integrity.ok ? "IDs are complete and unique" : "Missing, duplicate, or unknown roadmap entries"} tone={report.integrity.ok ? "success" : "danger"} />
    </div>}
    {report && <Surface title="Scoped product roadmap" eyebrow="SOURCE-OF-TRUTH STATUS">
      <p className="quiet-note">Statuses are read from ROADMAP.md and are not inferred from file presence. {report.counts.implemented} of {report.total} entries are currently marked “Implemented; tests passing”.</p>
      {!report.integrity.ok && <Callout tone="warning" title="Roadmap integrity needs review">Missing IDs: {report.integrity.missing_ids.join(", ") || "none"}. Duplicates: {report.integrity.duplicate_ids.join(", ") || "none"}. Unknown statuses: {report.integrity.unknown_status_ids.join(", ") || "none"}.</Callout>}
      <label className="event-filter"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter by ID, title, group, or status" aria-label="Search roadmap items" /></label>
      <div className="segmented-control" role="group" aria-label="Roadmap status filter">
        <button type="button" className={filter === "all" ? "active" : ""} onClick={() => setFilter("all")}>All</button>
        <button type="button" className={filter === "open" ? "active" : ""} onClick={() => setFilter("open")}>Open work</button>
        <button type="button" className={filter === "implemented" ? "active" : ""} onClick={() => setFilter("implemented")}>Implemented</button>
      </div>
      {loading ? <div className="loading-state" role="status">Reading ROADMAP.md…</div> : <div className="event-list">{visibleItems.map((item) => {
        const tone: Tone = item.status === "implemented" ? "success" : item.status === "in_progress" ? "warning" : item.status === "unknown" ? "danger" : "neutral";
        return <div className="event-row" key={item.id}><span className="event-marker" /><div><b>{item.id} · {item.title}</b><small>{item.group} · {item.status_label}</small></div><StatusPill tone={tone}>{item.status_label.toUpperCase()}</StatusPill></div>;
      })}{visibleItems.length === 0 && <EmptyState icon={Search} title="No roadmap items match" description="Change the search or status filter to see more entries." />}</div>}
      <p className="quiet-note">Showing {visibleItems.length} of {report.total} source entries · generated {formatTimestamp(report.generated_at)}.</p>
    </Surface>}
  </FeaturePage>;
}


function SoftwareUpdatesPage({ onNotify }: { onNotify: (message: string, tone?: Tone) => void }) {
  const [channel, setChannel] = useState<"beta" | "stable" | null>(null);
  const [status, setStatus] = useState<SoftwareUpdateStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [appliedVersion, setAppliedVersion] = useState<string | null>(null);

  const refresh = async (selectedChannel: "beta" | "stable" | undefined = channel ?? undefined) => {
    setLoading(true);
    setError("");
    try {
      const report = await axiomApi.softwareUpdateStatus(selectedChannel);
      setStatus(report);
      if (channel === null) setChannel(report.channel);
      if (appliedVersion && report.latest_version !== appliedVersion) setAppliedVersion(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not check for AXIOM updates.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void refresh(channel ?? undefined); }, [channel]);

  const applyUpdate = async () => {
    if (!status?.update_available || !status.installation.update_supported || applying) return;
    setApplying(true);
    setError("");
    setMessage("");
    try {
      const result = await axiomApi.applySoftwareUpdate(channel ?? undefined);
      setAppliedVersion(result.target_version);
      const scheduled = result.status === "scheduled";
      const notice = scheduled
        ? "The verified Windows update is staged. Close AXIOM so the installer can replace the executable and verify it."
        : "AXIOM " + result.target_version + " has been installed. Restart AXIOM and the Control Center to load it.";
      setMessage(notice);
      onNotify(notice, scheduled ? "warning" : "success");
      await refresh(channel ?? undefined);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The AXIOM update could not be installed.");
    } finally {
      setApplying(false);
    }
  };

  const supported = status?.installation.update_supported === true;
  const alreadyApplied = Boolean(status?.latest_version && appliedVersion === status.latest_version);
  return <FeaturePage
    page="updates"
    actions={<button type="button" className="button secondary-button" onClick={() => void refresh(channel ?? undefined)} disabled={loading || applying}><RefreshCcw size={16} /> {loading ? "Checking…" : "Check for updates"}</button>}
  >
    {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
    {message && <InlineAlert tone="success" role="status">{message}</InlineAlert>}
    <Surface title="Your installation" eyebrow="DETECTED DELIVERY METHOD">
      {loading && !status ? <div className="loading-state" role="status">Detecting installation and checking releases…</div> : status ? <>
        <div className="summary-grid">
          <SummaryCard icon={HardDrive} label="Installed from" value={status.installation.label} detail={status.installation.detection.replaceAll("_", " ")} tone="neutral" />
          <SummaryCard icon={FileCode2} label="Installed version" value={"v" + status.current_version} detail={status.installation.release_tag ? "Installer release " + status.installation.release_tag : "Release tag not recorded"} tone="neutral" />
          <SummaryCard icon={GitBranch} label="Release channel" value={status.channel.toUpperCase()} detail={status.channel === "beta" ? "Prereleases included" : "Stable releases only"} tone="neutral" />
          <SummaryCard icon={Check} label="Latest release" value={status.latest_version ? "v" + status.latest_version : "Unavailable"} detail={status.release?.published_at ? "Published " + formatTimestamp(status.release.published_at) : "No matching published release found"} tone={status.update_available ? "warning" : "success"} />
        </div>
        <div className="setting-row">
          <div><b>Release channel</b><span>Choose which release stream this installation checks. The initial selection follows the installer metadata.</span></div>
          <select aria-label="AXIOM update channel" value={channel ?? status.channel} onChange={(event) => setChannel(event.target.value as "beta" | "stable")} disabled={applying}>
            <option value="beta">Beta (includes prereleases)</option>
            <option value="stable">Stable only</option>
          </select>
        </div>
        {status.installation.source_ref && <p className="quiet-note">Install source reference: <code>{status.installation.source_ref}</code></p>}
        {status.release?.html_url && <p className="quiet-note">Release notes: <a href={status.release.html_url} target="_blank" rel="noreferrer">{status.release.name}</a></p>}
        {status.update_note && <InlineAlert tone="info">{status.update_note}</InlineAlert>}
        {status.update_available && supported ? <div className="integration-form-actions">
          <StatusPill tone="warning">UPDATE AVAILABLE</StatusPill>
          <button type="button" className="button primary-button" onClick={() => void applyUpdate()} disabled={applying || loading || alreadyApplied}>
            <ArrowDownToLine size={16} /> {applying ? "Verifying and installing…" : alreadyApplied ? "Update staged — restart required" : "Install v" + status.latest_version}
          </button>
        </div> : status.update_available ? <StatusPill tone="neutral">{status.installation.channel === "source_checkout" ? "MANUAL SOURCE UPDATE" : "MANUAL PACKAGE UPDATE"}</StatusPill> : <StatusPill tone="success">UP TO DATE</StatusPill>}
      </> : <EmptyState icon={ArrowDownToLine} title="Update information unavailable" description="Check that the local AXIOM API is running, then retry the release check." />}
    </Surface>
    <Surface title="Safe update behaviour" eyebrow="WHAT CHANGES">
      <div className="event-list">
        <div className="event-row"><span className="event-marker" /><div><b>Only the application distribution is replaced</b><small>The update follows this install type: Linux onedir or single-file release, AppImage, macOS standalone binary, staged Windows executable, source-based virtual environment, or a verified Python wheel. Debian and MSI installs stay with their package managers.</small></div></div>
        <div className="event-row"><span className="event-marker" /><div><b>Your data remains in place</b><small>AXIOM does not replace workspaces, registered model weights, datasets, account settings, or browser-local preferences during an application update.</small></div></div>
        <div className="event-row"><span className="event-marker" /><div><b>Install is explicit</b><small>AXIOM checks release metadata on page load and only changes the installation after you select Install. Use <code>axiom update --check</code> or <code>axiom update --auto</code> in the terminal.</small></div></div>
      </div>
    </Surface>
  </FeaturePage>;
}


function LogsPage() {
  const [events, setEvents] = useState<WorkspaceEvent[]>([]);
  const [filter, setFilter] = useState("");
  const [appliedFilter, setAppliedFilter] = useState("");
  const [total, setTotal] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState("");

  const refresh = async (search = appliedFilter) => {
    setLoading(true);
    setError("");
    try {
      const page = await axiomApi.eventsPage({ limit: 50, offset: 0, search });
      setEvents(page.events);
      setTotal(page.total);
      setHasMore(page.has_more);
      setAppliedFilter(search);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load workspace events.");
    } finally {
      setLoading(false);
    }
  };

  const loadMore = async () => {
    if (!hasMore || loading || loadingMore) return;
    setLoadingMore(true);
    setError("");
    try {
      const page = await axiomApi.eventsPage({ limit: 50, offset: events.length, search: appliedFilter });
      setEvents((current) => [...current, ...page.events]);
      setTotal(page.total);
      setHasMore(page.has_more);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Older workspace events could not be loaded.");
    } finally {
      setLoadingMore(false);
    }
  };

  useEffect(() => { void refresh(""); }, []);

  return <FeaturePage page="logs" actions={<button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading}><RefreshCcw size={16} /> {loading ? "Refreshing" : "Refresh"}</button>}>
    <Surface title="Workspace event stream" eyebrow="LOCAL / RECENT" action={<StatusPill tone={total ? "success" : "neutral"}>{total} EVENTS</StatusPill>}>
      <div className="event-filter"><Search size={15} /><input value={filter} onChange={(event) => setFilter(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") void refresh(filter.trim()); }} placeholder="Filter by action or detail" aria-label="Filter workspace events" /><button type="button" className="button secondary-button" onClick={() => void refresh(filter.trim())} disabled={loading}>Search</button></div>
      {error && <InlineAlert tone="warning" role="alert">{error}</InlineAlert>}
      {loading ? <div className="loading-state" role="status">Loading local events…</div> : events.length ? <div className="event-list">{events.map((event, index) => <div className="event-row" key={event.timestamp + "-" + index}><span className="event-marker" /><div><b>{event.action.replaceAll(".", " / ")}</b><small>{event.detail || "Completed"} · {formatTimestamp(event.timestamp)}</small></div></div>)}</div> : <EmptyState icon={TerminalSquare} title={appliedFilter ? "No events match" : "No workspace events yet"} description={appliedFilter ? "Try a different filter." : "Successful model registration, dataset profiling, and training plans appear here."} />}
      {hasMore && <div className="pagination-actions"><small>Showing {events.length} of {total} events</small><button type="button" className="button secondary-button" onClick={() => void loadMore()} disabled={loadingMore}>{loadingMore ? "Loading…" : "Load older events"}</button></div>}
    </Surface>
    <div className="log-contract"><span><FileCode2 size={15} /> Event retention</span><code>Recent local actions · in memory · bounded</code></div>
  </FeaturePage>;
}

const cliGuiMappings: Array<{ command: string; description: string; page: Page; destination: string }> = [
  { command: "axiom doctor / status", description: "Workspace readiness, diagnostics and local backend health.", page: "diagnostics", destination: "Diagnostics" },
  { command: "axiom summary / guide / check", description: "First-run orientation, project state and suggested next steps.", page: "dashboard", destination: "Control center" },
  { command: "axiom dataset profile / manifest / quality", description: "Bounded profiling, dataset manifests and configurable quality checks.", page: "datasets", destination: "Datasets" },
  { command: "axiom model search / compatibility", description: "Search local model files and review hardware compatibility.", page: "models", destination: "Models" },
  { command: "axiom engine discover / adapter compatibility / quantization estimate", description: "Trusted local model inventory, adapter checks and native memory estimates.", page: "quantizer", destination: "Quantization Lab" },
  { command: "axiom fine-tuning status / jobs / start", description: "Inspect the fine-tuning runtime and manage supported local jobs.", page: "training", destination: "Training" },
  { command: "axiom diagnostics support-bundle / runtime-connectors", description: "Review backend diagnostics and prepare a privacy-aware support bundle.", page: "diagnostics", destination: "Diagnostics" },
  { command: "axiom runtime traces / connectors", description: "Inspect metadata-only runtime traces and connected runtime capabilities.", page: "runtime", destination: "Runtime" },
  { command: "axiom api playground / openapi", description: "Inspect the allowlisted read-only API surface from the browser.", page: "api-playground", destination: "API Playground" },
  { command: "axiom system info / tools", description: "Hardware information and developer-tool availability.", page: "diagnostics", destination: "Diagnostics" },
  { command: "axiom init / project / config validate", description: "Project setup and safe configuration checks.", page: "dashboard", destination: "Control center" },
  { command: "axiom model list / info / inspect / analyze", description: "Model registry, metadata, local inspection and sizing.", page: "models", destination: "Models" },
  { command: "axiom model add / update / pull / import / export / remove", description: "Model lifecycle operations and local model files.", page: "models", destination: "Models" },
  { command: "axiom hf login / status / logout", description: "Hugging Face access and model discovery workflows.", page: "models", destination: "Models" },
  { command: "axiom dataset inspect / stats / validate / clean", description: "Dataset quality reports and supported cleaning operations.", page: "datasets", destination: "Datasets" },
  { command: "axiom train plan", description: "Hardware-aware training plans and local fine-tuning.", page: "training", destination: "Training" },
  { command: "axiom experiment list / show / update / delete", description: "Saved experiment records and evaluation history.", page: "evaluation", destination: "Evaluation" },
  { command: "axiom workflow …", description: "Build, validate, duplicate and inspect local workflow designs.", page: "workflows", destination: "Workflows" },
  { command: "axiom evaluation …", description: "Offline scoring, baselines and regression checks.", page: "evaluation", destination: "Evaluation" },
  { command: "axiom engine status / models / run / unload", description: "AXIOM-native local Llama/Mistral inference and model lifecycle.", page: "runtime", destination: "Runtime" },
  { command: "axiom infer … / supercompress …", description: "Local inference and separate compression workflows.", page: "runtime", destination: "Runtime" },
  { command: "axiom optimize …", description: "Hardware-aware optimization and memory budgeting.", page: "optimizer", destination: "Agent Optimizer" },
  { command: "axiom mcp permissions / profile / allow / revoke / serve", description: "Default-deny MCP profiles and tool permission decisions.", page: "mcp", destination: "MCP inspector" },
  { command: "axiom integration list / add / remove / doctor", description: "Review configured integrations and their connection status.", page: "diagnostics", destination: "Diagnostics" },
  { command: "axiom roadmap / module", description: "Review planned scope and discover shipped GUI modules.", page: "roadmap", destination: "Roadmap" },
  { command: "axiom update / version", description: "Check the matching release channel and update the current AXIOM installation safely.", page: "updates", destination: "Software updates" },
  { command: "axiom completion / version / gui", description: "CLI-native entry points that remain available for terminal users.", page: "settings", destination: "Settings" },
];

function SettingsPage({
  theme,
  setTheme,
  setPage,
  onChangePassword,
  preferences,
  onSavePreferences,
}: {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  setPage: (page: Page) => void;
  onChangePassword: () => void;
  preferences: AppPreferences;
  onSavePreferences: (preferences: AppPreferences) => string | null;
}) {
  const [draft, setDraft] = useState<AppPreferences>(() => ({ ...preferences }));
  const [saveError, setSaveError] = useState("");
  const [saved, setSaved] = useState(false);
  const [metadataBusy, setMetadataBusy] = useState(false);
  const [metadataReplace, setMetadataReplace] = useState(false);
  const [pendingMetadataImport, setPendingMetadataImport] = useState<{ file: File; replace: boolean } | null>(null);
  const [metadataMessage, setMetadataMessage] = useState("");
  const [metadataError, setMetadataError] = useState("");
  const [frontendErrors, setFrontendErrors] = useState<readonly FrontendErrorRecord[]>(() => [...frontendErrorRecords()]);
  const conflict = draft.lowPowerMode && draft.dashboardRefreshSeconds > 0;

  useEffect(() => {
    const refresh = () => setFrontendErrors([...frontendErrorRecords()]);
    window.addEventListener("axiom:frontend-error", refresh);
    return () => window.removeEventListener("axiom:frontend-error", refresh);
  }, []);

  const update = <K extends keyof AppPreferences>(key: K, value: AppPreferences[K]) => {
    setDraft((current) => ({ ...current, [key]: value }));
    setSaved(false);
    setSaveError("");
  };
  const save = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const validation = validatePreferences(draft);
    if (validation) { setSaveError(validation); return; }
    const result = onSavePreferences(draft);
    if (result) { setSaveError(result); return; }
    setSaveError("");
    setSaved(true);
  };

  const exportWorkspaceMetadata = async () => {
    setMetadataBusy(true);
    setMetadataError("");
    setMetadataMessage("");
    try {
      const blob = await axiomApi.exportWorkspaceMetadata();
      downloadBlob(blob, "axiom-workspace-metadata.zip");
      setMetadataMessage("Workspace metadata archive exported.");
    } catch (error) {
      setMetadataError(error instanceof Error ? error.message : "Workspace metadata export failed.");
    } finally {
      setMetadataBusy(false);
    }
  };

  const importWorkspaceMetadata = (file: File | null) => {
    if (!file) return;
    setMetadataError("");
    setPendingMetadataImport({ file, replace: metadataReplace });
  };

  const confirmWorkspaceMetadataImport = async () => {
    if (!pendingMetadataImport) return;
    setMetadataBusy(true);
    setMetadataError("");
    setMetadataMessage("");
    try {
      const result = await axiomApi.importWorkspaceMetadata(pendingMetadataImport.file, pendingMetadataImport.replace);
      const counts = Object.entries(result.imported).map(([name, count]) => `${name.replaceAll("_", " ")}: ${count}`).join(" · ");
      setMetadataMessage(`Metadata ${result.mode} completed. ${counts}`);
      setPendingMetadataImport(null);
    } catch (error) {
      setMetadataError(error instanceof Error ? error.message : "Workspace metadata import failed.");
      setPendingMetadataImport(null);
    } finally {
      setMetadataBusy(false);
    }
  };

  return <FeaturePage page="settings">
    <div className="settings-grid">
      <Surface title="Appearance" eyebrow="INTERFACE">
        <div className="setting-row"><div><b>Theme</b><span>Choose how AXIOM appears on this device.</span></div><div className="segmented-control" role="group" aria-label="Theme"><button type="button" className={theme === "dark" ? "active" : ""} onClick={() => setTheme("dark")}><Moon size={15} /> Dark</button><button type="button" className={theme === "light" ? "active" : ""} onClick={() => setTheme("light")}><Sun size={15} /> Light</button></div></div>
        <div className="surface-divider" />
        <div className="setting-row"><div><b>Command search</b><span>Use the keyboard shortcut to jump between workspace views.</span></div><kbd className="shortcut-key"><Command size={12} /> K</kbd></div>
      </Surface>
      <Surface title="Session and preferences" eyebrow="CUSTOMIZATION">
        <form className="settings-preferences" onSubmit={save}>
          <div className="settings-preference-grid">
            <label className="field settings-field">
              <span className="field-label-row"><span>Session timeout (minutes)</span><span>1–300</span></span>
              <input aria-label="Session timeout (minutes)" type="number" min={1} max={300} step={1} value={draft.sessionTimeoutMinutes} onChange={(event) => update("sessionTimeoutMinutes", Number(event.target.value))} required />
              <small>Sign out after this period without activity, including remembered sessions. The timer runs in this browser profile.</small>
            </label>
            <label className="field settings-field">
              <span className="field-label-row"><span>Accent color</span></span>
              <select aria-label="Accent color" value={draft.accentColor} onChange={(event) => update("accentColor", event.target.value as AccentColor)}>
                <option value="lime">AXIOM lime</option><option value="blue">Cobalt blue</option><option value="violet">Violet</option>
              </select>
              <small>Changes interactive highlights and focus indicators across the interface.</small>
            </label>
            <label className="field settings-field">
              <span className="field-label-row"><span>Interface density</span></span>
              <select aria-label="Interface density" value={draft.density} onChange={(event) => update("density", event.target.value as LayoutDensity)}>
                <option value="comfortable">Comfortable</option><option value="compact">Compact</option>
              </select>
              <small>Compact mode reduces padding in cards and rows.</small>
            </label>
            <label className="field settings-field">
              <span className="field-label-row"><span>Dashboard health refresh</span></span>
              <select aria-label="Dashboard health refresh" value={draft.dashboardRefreshSeconds} onChange={(event) => update("dashboardRefreshSeconds", Number(event.target.value))}>
                <option value={0}>Off</option><option value={5}>Every 5 seconds</option><option value={10}>Every 10 seconds</option><option value={15}>Every 15 seconds</option><option value={30}>Every 30 seconds</option><option value={60}>Every minute</option><option value={120}>Every 2 minutes</option>
              </select>
              <small>Controls periodic health polling on the Control Center dashboard.</small>
            </label>
          </div>
          <label className="setting-toggle">
            <span><b>Reduce motion</b><small>Minimize animated transitions and scrolling movement.</small></span>
            <input aria-label="Reduce motion" type="checkbox" checked={draft.reduceMotion} onChange={(event) => update("reduceMotion", event.target.checked)} />
          </label>
          <label className="setting-toggle">
            <span><b>Low-power mode</b><small>Reduce visual motion and disable background dashboard polling.</small></span>
            <input aria-label="Low-power mode" type="checkbox" checked={draft.lowPowerMode} onChange={(event) => update("lowPowerMode", event.target.checked)} />
          </label>
          {conflict && <InlineAlert tone="warning" role="alert">Low-power mode and recurring dashboard refresh conflict. Set Dashboard health refresh to Off or disable low-power mode before saving.</InlineAlert>}
          {saveError && <InlineAlert tone="danger" role="alert">{saveError}</InlineAlert>}
          {saved && <InlineAlert tone="success">Preferences saved for this browser profile.</InlineAlert>}
          <div className="settings-save-row">
            <button type="submit" className="button primary-button" disabled={conflict}><Check size={15} /> Save preferences</button>
            <button type="button" className="button secondary-button" onClick={() => { setDraft({ ...DEFAULT_PREFERENCES }); setSaveError(""); setSaved(false); }}>Reset form</button>
          </div>
        </form>
      </Surface>
      <Surface title="Security" eyebrow="LOCAL ADMINISTRATOR">
        <div className="setting-row"><div><b>Administrator password</b><span>Changing it ends the current session and returns to sign in.</span></div><button type="button" className="button secondary-button" onClick={onChangePassword}><KeyRound size={15} /> Change password</button></div>
        <div className="surface-divider" />
        <div className="setting-row"><div><b>Session timeout</b><span>The saved inactivity timeout is enforced on this browser, even when Remember me is selected.</span></div><StatusPill tone="neutral">{preferences.sessionTimeoutMinutes} MINUTES</StatusPill></div>
        <p className="quiet-note">This protects AXIOM's local browser sign-in screen; it is not a replacement for server-side authentication when exposing an API on a network.</p>
      </Surface>
      <Surface title="Data and retention" eyebrow="LOCAL / REVIEWABLE">
        <p className="quiet-note">AXIOM keeps project metadata and generated files on your computer. Runtime request traces are bounded to 200 metadata-only records in memory; prompt and response bodies are not stored in that trace buffer.</p>
        <div className="setting-row"><div><b>Runtime request traces</b><span>Review trace metadata or clear the in-memory history from the Runtime page.</span></div><button type="button" className="button secondary-button" onClick={() => setPage("runtime")}>Review traces</button></div>
        <div className="surface-divider" />
        <p className="quiet-note">Deleting a registry entry or saved plan does not delete a checkpoint, dataset, or run output. Files at chosen output paths remain until you remove them yourself.</p>
        <a href="https://github.com/manit6752025/AXIOM-AI/blob/latest/development/docs/DATA-RETENTION.md" target="_blank" rel="noreferrer">Read the data retention and deletion guide</a>
      </Surface>
      <Surface title="Frontend error reports" eyebrow="LOCAL / REDACTED" action={<StatusPill tone={frontendErrors.length ? "warning" : "success"}>{frontendErrors.length} RETAINED</StatusPill>}>
        <p className="quiet-note">AXIOM retains up to 25 recent browser errors for this open tab only. Before an error is displayed or retained, credential fields, authorization values, request tokens, prompts, and data values are replaced with <code>[REDACTED]</code>. Reports are never sent automatically.</p>
        {frontendErrors.length ? <><div className="frontend-error-list" aria-label="Redacted frontend errors">{frontendErrors.map((entry) => <div className="frontend-error-row" key={entry.id}><b>{entry.source.toUpperCase()}</b><span>{entry.message}</span><small>{formatTimestamp(entry.occurredAt)}</small></div>)}</div><button type="button" className="button secondary-button" onClick={() => clearFrontendErrorRecords()}><Trash2 size={15} /> Clear local reports</button></> : <EmptyState icon={ShieldCheck} title="No frontend errors retained" description="New browser and API errors will appear here only after redaction; nothing is transmitted automatically." />}
      </Surface>
      <Surface title="Workspace metadata transfer" eyebrow="PORTABLE PROJECT METADATA">
        <p className="quiet-note">Export or import the local model registry, workflow designs, experiment plans, evaluation reports, and agent task profiles. Imports are validated and merged by default; conflicts stop the entire import before any records are written.</p>
        <p className="quiet-note">Archives exclude axiom.yaml, credentials, MCP permission grants, external integration commands and URLs, prediction-job history, datasets, model weights, checkpoints, and generated files. Review an archive before sharing it: registry and report metadata can still contain workspace-relative or local paths.</p>
        <div className="settings-save-row">
          <button type="button" className="button primary-button" onClick={() => void exportWorkspaceMetadata()} disabled={metadataBusy}><ArrowDownToLine size={15} /> {metadataBusy ? "Working…" : "Export workspace metadata"}</button>
          <label className="button secondary-button" style={{ display: "inline-flex", alignItems: "center", gap: 8, cursor: metadataBusy ? "not-allowed" : "pointer" }}>
            <Upload size={15} /> Import archive
            <input
              aria-label="Import workspace metadata archive"
              type="file"
              accept=".zip,application/zip"
              disabled={metadataBusy}
              onChange={(event) => {
                const file = event.currentTarget.files?.[0] ?? null;
                void importWorkspaceMetadata(file);
                event.currentTarget.value = "";
              }}
              style={{ display: "none" }}
            />
          </label>
        </div>
        <label className="setting-toggle">
          <span><b>Replace included collections</b><small>When enabled, replace matching archive collections instead of merging. Omitted collections and unrelated workspace files remain untouched.</small></span>
          <input aria-label="Replace included metadata collections" type="checkbox" checked={metadataReplace} onChange={(event) => setMetadataReplace(event.target.checked)} disabled={metadataBusy} />
        </label>
        {metadataError && <InlineAlert tone="danger" role="alert">{metadataError}</InlineAlert>}
        {metadataMessage && <InlineAlert tone="success" role="status">{metadataMessage}</InlineAlert>}
        <p className="quiet-note">CLI: <code>axiom workspace metadata export</code> · <code>axiom workspace metadata import archive.zip</code></p>
      </Surface>
      <Surface title="CLI feature map" eyebrow="COMMANDS → GUI">
        <p className="quiet-note">Open the matching AXIOM Control Center page for each command family. Use Copy to keep the corresponding CLI command handy; terminal-only actions such as shell completion remain accessible through the CLI.</p>
        {cliGuiMappings.map((item) => <div className="setting-row cli-map-row" key={item.command}>
          <div><b>{item.command}</b><span>{item.description}</span></div>
          <button type="button" className="button secondary-button" onClick={() => setPage(item.page)}>Open {item.destination}</button>
        </div>)}
      </Surface>
      <Surface title="Integration boundary" eyebrow="HONEST STATE">
        <Callout tone="info" title="Local API integration">The dashboard, model registry, dataset profiler, training planner, hardware snapshot, persistent plan history, diagnostics, and event log share the local FastAPI contract. CLI mapping opens these GUI equivalents rather than pretending terminal-only shell operations run inside the browser.</Callout>
      </Surface>
    </div>
    {pendingMetadataImport && <ConfirmationDialog
      titleId="metadata-import-title"
      descriptionId="metadata-import-description"
      eyebrow={pendingMetadataImport.replace ? "REPLACE WORKSPACE METADATA" : "MERGE WORKSPACE METADATA"}
      title={pendingMetadataImport.replace ? "Replace included collections?" : "Merge workspace metadata?"}
      description={pendingMetadataImport.replace
        ? "Matching collections present in this archive will be replaced. Collections omitted from the archive and unrelated files remain unchanged."
        : "Metadata from this archive will be merged into the workspace. Existing records are preserved and conflicting IDs are rejected."}
      confirmLabel={pendingMetadataImport.replace ? "Replace included collections" : "Merge metadata"}
      confirmTone={pendingMetadataImport.replace ? "danger" : "primary"}
      busyLabel="Importing…"
      busy={metadataBusy}
      onCancel={() => setPendingMetadataImport(null)}
      onConfirm={() => void confirmWorkspaceMetadataImport()}
    />}
  </FeaturePage>;
}


function Surface({ title, eyebrow, action, children, className = "" }: { title: string; eyebrow?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`surface ${className}`}><div className="surface-head"><div>{eyebrow && <p className="surface-eyebrow">{eyebrow}</p>}<h2>{title}</h2></div>{action && <div className="surface-action">{action}</div>}</div>{children}</section>;
}

function InfoCard({ icon: Icon, label, value, detail, tone }: { icon: LucideIcon; label: string; value: string; detail: string; tone: Tone }) {
  return <div className="info-card"><div className="info-card-head"><span>{label}</span><Icon size={17} /></div><strong>{value}</strong><StatusPill tone={tone}>{detail}</StatusPill></div>;
}

function StatusPill({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`status-pill ${tone}`}><i />{children}</span>;
}

function InlineAlert({ tone, children, role = "status" }: { tone: Tone; children: ReactNode; role?: "status" | "alert" }) {
  return <div className={`inline-alert ${tone}`} role={role}><CircleAlert size={15} />{children}</div>;
}

function Callout({ tone, title, children }: { tone: Tone; title: string; children: ReactNode }) {
  return <div className={`callout ${tone}`}><div className="callout-icon">{tone === "warning" ? <TriangleAlert size={16} /> : <CircleAlert size={16} />}</div><div><b>{title}</b><p>{children}</p></div></div>;
}

function CliReference({ command, disabled = false }: { command: string; disabled?: boolean }) {
  return <button type="button" className="cli-reference" disabled={disabled} onClick={() => navigator.clipboard?.writeText(command)}><TerminalSquare size={15} /><code>{command}</code><span>{disabled ? "Unavailable" : "Copy"}</span></button>;
}

function DiagnosticRow({ icon: Icon, title, detail, state, tone }: { icon: LucideIcon; title: string; detail: string; state: string; tone: Tone }) {
  return <div className="diagnostic-row"><span className={`diagnostic-icon ${tone}`}><Icon size={16} /></span><div><b>{title}</b><span>{detail}</span></div><StatusPill tone={tone}>{state}</StatusPill></div>;
}

function ChangePasswordDialog({ onClose, onSuccess }: { onClose: () => void; onSuccess: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showCurrent, setShowCurrent] = useState(false);
  const [showNext, setShowNext] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [success, setSuccess] = useState(false);
  const checks = getPasswordChecks(next);
  const complete = Object.values(checks).every(Boolean) && next.length > 0 && next === confirm;



  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setSaving(true);

    try {
      const validCurrent = await verifyAdministrator(getAdministratorName(), current);
      if (!validCurrent) {
        setError("Current password is incorrect.");
        return;
      }
      if (!complete) {
        setError("The new password does not meet all requirements.");
        return;
      }
      await saveAdministrator(getAdministratorName(), next);
      setSuccess(true);
      window.setTimeout(onSuccess, 1300);
    } catch {
      setError("Unable to change the administrator password.");
    } finally {
      setSaving(false);
    }
  }

  return <AccessibleDialog titleId="password-dialog-title" descriptionId="password-dialog-description" onClose={onClose} closeDisabled={saving} initialFocusRef={closeRef}>
      {success ? <div className="dialog-success"><div className="success-mark"><Check size={24} /></div><p className="eyebrow">SECURITY / UPDATED</p><h2 id="password-dialog-title">Password changed.</h2><p id="password-dialog-description">Returning to the AXIOM sign in screen...</p></div> : <form onSubmit={submit}>
        <div className="dialog-head"><div><p className="eyebrow">SECURITY / LOCAL ADMINISTRATOR</p><h2 id="password-dialog-title">Change password</h2></div><button ref={closeRef} type="button" className="icon-button" aria-label="Close change password dialog" onClick={onClose}><X size={17} /></button></div>
        <p id="password-dialog-description" className="form-intro">Changing the password ends the current session after the update.</p>
        <Field label="Current password" htmlFor="current-password" action={<button type="button" className="field-action" aria-pressed={showCurrent} onClick={() => setShowCurrent((value) => !value)}>{showCurrent ? "Hide" : "Show"}</button>}><input id="current-password" type={showCurrent ? "text" : "password"} value={current} onChange={(event) => setCurrent(event.target.value)} autoComplete="current-password" /></Field>
        <Field label="New password" htmlFor="new-password" action={<button type="button" className="field-action" aria-pressed={showNext} onClick={() => setShowNext((value) => !value)}>{showNext ? "Hide" : "Show"}</button>}><input id="new-password" type={showNext ? "text" : "password"} value={next} onChange={(event) => setNext(event.target.value)} autoComplete="new-password" /></Field>
        <div className="requirements"><Requirement ok={checks.length} label="8+ characters" /><Requirement ok={checks.upper} label="Uppercase letter" /><Requirement ok={checks.lower} label="Lowercase letter" /><Requirement ok={checks.number} label="Contains a number" /></div>
        <Field label="Confirm new password" htmlFor="confirm-password" hint={confirm.length > 0 ? (next === confirm ? "Passwords match" : "Passwords do not match") : undefined} hintTone={next === confirm && confirm.length > 0 ? "success" : "default"}><input id="confirm-password" type="password" value={confirm} onChange={(event) => setConfirm(event.target.value)} autoComplete="new-password" /></Field>
        {error && <InlineAlert tone="danger" role="alert">{error}</InlineAlert>}
        <button type="submit" className="button primary-button full-width" disabled={!complete || saving}>{saving ? "Changing password..." : "Change password"}<ArrowRight size={17} /></button>
      </form>}
  </AccessibleDialog>;
}

function NoticeToast({ notice, onDismiss }: { notice: Notice; onDismiss: () => void }) {
  return <div className={`notice-toast ${notice.tone}`} role="status"><span className="notice-icon">{notice.tone === "success" ? <CircleCheck size={16} /> : notice.tone === "warning" ? <TriangleAlert size={16} /> : <CircleAlert size={16} />}</span><span>{notice.message}</span><button type="button" className="toast-close" aria-label="Dismiss notification" onClick={onDismiss}><X size={15} /></button></div>;
}

export default App;
