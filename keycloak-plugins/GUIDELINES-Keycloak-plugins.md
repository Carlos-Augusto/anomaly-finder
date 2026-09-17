# Generic Plugin Architecture & Extension Blueprint

To maximize developer productivity, minimize architectural friction, and ensure seamless runtime discovery by Keycloak, every new plugin module follows a standardized, decoupled layout. This structure guarantees that additions integrate cleanly with the existing Maven build lifecycle, static verification rules, and Keycloak's `ServiceLoader` SPI mechanism with minimal overhead.

---

## Standardized Directory & Package Layout

All plugins are organized under the unified root namespace `plugins.<plugin-name>`, alongside corresponding test suites and ServiceLoader provider registrations:

```
keycloak-plugins/
└── src/
    ├── main/
    │   ├── java/plugins/<plugin-name>/
    │   │   ├── <Plugin>Factory.java        # Factory instantiating provider, defining ID & configuration
    │   │   ├── <Plugin>Provider.java       # Core execution logic (Authenticator, Validator, EventListener, etc.)
    │   │   ├── model/                      # Domain models, records, DTOs, or configuration POJOs
    │   │   │   └── <Plugin>Config.java
    │   │   ├── service/                    # Business logic, HTTP clients, or caching helpers
    │   │   │   └── <Plugin>Service.java
    │   │   └── README.md                   # Dedicated plugin usage and configuration documentation
    │   └── resources/
    │       └── META-INF/services/
    │           └── <Keycloak-Factory-Interface-FQCN>  # SPI declaration entry for runtime discovery
    └── test/java/plugins/<plugin-name>/
        ├── <Plugin>FactoryTest.java        # Unit tests verifying factory metadata & configuration
        └── <Plugin>Test.java               # Unit tests verifying provider behavior with Mockito
```

---

## Core Anatomy of a Plugin Component

Each extension is decomposed into specialized, reusable parts to maximize maintainability and reduce technical debt:

### 1. The Factory Component (`<Plugin>Factory.java`)
- Implements the respective Keycloak SPI factory interface (such as `ValidatorFactory`, `AuthenticatorFactory`, `EventListenerProviderFactory`, or a custom `ProviderFactory<T>`).
- Defines the unique `PROVIDER_ID` string used by Keycloak to reference and configure the plugin.
- Declares configuration metadata and properties (`ProviderConfigProperty`) shown in the Keycloak Admin Console.
- Manages lifecycle operations (`init`, `postInit`, `close`) and instantiates the runtime provider per session (`create(KeycloakSession session)`).

### 2. The Runtime Provider Implementation (`<Plugin>Provider.java`)
- Implements the SPI behavior interface (e.g., `Validator`, `Authenticator`, `EventListenerProvider`, or a custom domain interface).
- Executes validation rules, intercepts authentication steps, processes admin/auth events, or exposes domain services.
- Leverages shared utilities from `plugins.common` (such as `TimedCache`, `UserProfileHelper`, or `LocalizationHelper`) to eliminate duplicate code, reduce memory overhead, and ensure consistent behavior across all modules.

### 3. Service Provider Registration (`META-INF/services/`)
- Registers the fully qualified class name of `<Plugin>Factory` inside the corresponding `META-INF/services/<interface-name>` file.
- Enables Keycloak's `java.util.ServiceLoader` subsystem to automatically discover and load the extension upon startup without manual configuration bindings.

### 4. Isolated Unit Verification (`<Plugin>Test.java`)
- Mirrored package layout in `src/test/java/plugins/<plugin-name>/`.
- Employs JUnit 5 and Mockito to mock Keycloak dependencies (`KeycloakSession`, `RealmModel`, `AuthenticationFlowContext`, `ValidationContext`), providing rapid feedback cycles and robust regression prevention without runtime overhead.

---

## Streamlined Implementation Workflow

To deliver maximum value with minimal friction, follow this systematic workflow:

```
Step 1: Create Package
        └── src/main/java/plugins/<new-plugin>/

Step 2: Implement Logic & Factory
        ├── <NewPlugin>Provider.java (Implements target SPI interface)
        └── <NewPlugin>Factory.java  (Implements corresponding Factory & ID)

Step 3: Register SPI in META-INF/services
        └── Append factory class name (plugins.<new-plugin>.<NewPlugin>Factory)
            to existing or new interface descriptor file

Step 4: Add Unit Tests
        └── src/test/java/plugins/<new-plugin>/<NewPlugin>Test.java

Step 5: Verify & Package
        └── Run 'mvn clean verify' (Compiles, formats via Spotless, validates PMD rules, executes tests)
```

By maintaining this uniform, flattened namespace and standardized structure, the codebase minimizes onboarding friction, simplifies refactoring, and ensures consistent quality and performance across all Keycloak extensions.
