import Lake
open Lake DSL

package «IsingFourCycle» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩,
    ⟨`warningAsError, true⟩
  ]

@[default_target]
lean_lib «IsingFourCycle» where
  roots := #[`IsingFourCycle.Core, `IsingFourCycle.AuditAxioms]
