import argparse
from src.data import read_pairs, split_product
from src.chemistry import validate_deepsmiles

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train", required=True); p.add_argument("--val", required=True); p.add_argument("--test", required=True)
    a=p.parse_args()
    total=0
    for name,path in [("train",a.train),("validation",a.val),("test",a.test)]:
        pairs=read_pairs(path); bad=0; chem_bad=0
        print(f"\n{name}: {len(pairs)} usable rows")
        for src,tgt,line in pairs:
            total+=1
            try: split_product(src)
            except Exception as e:
                bad+=1; print(f"  row {line}: invalid product prefix: {e}"); continue
            for label,s in [("product",src),("reactant",tgt)]:
                ok,msg=validate_deepsmiles(s, has_rx=(label=="product"))
                if not ok:
                    chem_bad+=1; print(f"  row {line} {label}: {msg}")
        print(f"  prefix errors: {bad}; DeepSMILES/RDKit warnings: {chem_bad}")
    print(f"\nChecked {total} rows. Review warnings; some datasets intentionally use nonstandard atoms or mapped strings.")

if __name__=="__main__": main()
