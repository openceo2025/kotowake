"""Gold-world diagnostic adapter; MUST NOT supply R3 model evaluation inputs."""
import json
from ..core import (
    SortId, SymbolId, VarId, PredicateId, SourceId, ConstantRef, VariableRef,
    TypedEquality, Literal, Polarity, Atom, PredicateSignature, RoleSpec, RoleId, Binding,
)
from ..connection.program import (
    SortDomain, FunctionSignature, AttributeSlot, SourceBundle, SlotQuery, MeaningProgram,
)


def candidate_programs(world):
    entity, name = SortId("entity"), SortId("name")
    domains = (SortDomain(entity, tuple(SymbolId(e["id"]) for e in world["entities"])),
               SortDomain(name, tuple(SymbolId(n) for n in world["name_domain"])))
    function = FunctionSignature(PredicateId("name_of"), entity, name)
    slots = tuple(AttributeSlot(VarId(e["id"]), function, ConstantRef(SymbolId(e["id"]), entity)) for e in world["entities"])
    sources = [SourceBundle(SourceId("name." + e["id"]), (TypedEquality(
        VariableRef(VarId(e["id"]), name), ConstantRef(SymbolId(e["name"]), name)),)) for e in world["entities"]]
    signature = PredicateSignature(PredicateId("owns"), (RoleSpec(RoleId("owner"), entity), RoleSpec(RoleId("owned"), entity)))
    for a, b in world["edges"]:
        atom = Atom(signature, (Binding(RoleId("owner"), ConstantRef(SymbolId(a), entity)),
                                Binding(RoleId("owned"), ConstantRef(SymbolId(b), entity))))
        source_id = "owns." + json.dumps([a, b], ensure_ascii=False, separators=(",", ":"))
        sources.append(SourceBundle(SourceId(source_id), (Literal(atom, Polarity.POSITIVE),)))
    return {e["id"]: MeaningProgram(domains, slots, tuple(sources), SlotQuery(VarId(e["id"]))) for e in world["entities"]}
