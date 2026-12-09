import re
def validate_deepsmiles(text, has_rx=False):
    s=str(text).strip()
    if has_rx:
        m=re.match(r"^<RX_(10|[1-9])>",s)
        if not m: return False, "missing <RX_1> ... <RX_10> prefix"
        s=s[m.end():]
    try:
        import deepsmiles
        converter=deepsmiles.Converter(rings=True, branches=True)
        # Dot-separated reactants are decoded component-by-component.
        components=s.split(".")
        decoded=[converter.decode(c) for c in components if c]
        if not decoded: return False, "empty molecule"
    except Exception as e:
        return False, f"DeepSMILES decode failed: {e}"
    try:
        from rdkit import Chem
        for smi in decoded:
            mol=Chem.MolFromSmiles(smi)
            if mol is None: return False, f"RDKit could not parse decoded SMILES: {smi[:80]}"
    except ImportError:
        return True, "DeepSMILES decoded (RDKit not installed)"
    except Exception as e:
        return False, f"RDKit check failed: {e}"
    return True, "valid"
