-- ═══════════════════════════════════════════════════════════════
-- Privacy Gateway — Knowledge Graph Schema  v0.6.0
-- ═══════════════════════════════════════════════════════════════
-- Uses Apache AGE (A Graph Extension) for PostgreSQL.
-- Stores identity relationships as a proper knowledge graph:
--
--   (David Kim) --[HAS_EMAIL]--> (d.kim@access.test)
--   (David Kim) --[TREATED_BY]--> (Dr. Marcus Reed)
--   (David Kim) --[DIAGNOSED_WITH]--> (Suspected Sleep Apnea)
--   (David Kim) --[INSURED_BY]--> (Aetna Health)
--
-- Cypher queries enable multi-hop traversals and relationship
-- reasoning that flat tables cannot support.
-- ═══════════════════════════════════════════════════════════════

-- Load the AGE extension
CREATE EXTENSION IF NOT EXISTS age;

-- Load AGE into the search path
LOAD 'age';
SET search_path = ag_catalog, "$user", public;

-- Create the identity knowledge graph
SELECT create_graph('identity_graph');
