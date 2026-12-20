# Nexora system architecture

## Proposed flow
1. Structured input interface.
2. Input validation.
3. Evidence-backed knowledge base.
4. Rule-based inference engine.
5. Safety and decision policy.
6. Classification/recommendation or human referral.
7. Decision trace and evaluation logging.

## Design principles
- Keep material classification separate from local collection acceptance.
- Every operational rule must have a source ID, scope, priority and review status.
- Safety and uncertainty checks take precedence over ordinary recommendations.
- If no supported rule applies, abstain or request verification.
- Update this document to match the architecture actually implemented.
