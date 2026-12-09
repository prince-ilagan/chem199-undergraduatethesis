import argparse, torch
from torch.utils.data import DataLoader
from src.data import read_pairs, load_vocab, ReactionDataset, collate
from src.model import Seq2Seq
from src.chemistry import validate_deepsmiles

def decode(ids, inv, eos):
    out=[]
    for i in ids:
        if i==eos: break
        tok=inv.get(int(i),"<unk>")
        if tok not in ("<bos>","<pad>"): out.append(tok)
    return "".join(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--batch-size",type=int,default=64); p.add_argument("--beam-size",type=int,default=5); p.add_argument("--max-length",type=int,default=None)
    p.add_argument("--output",default="evaluation_predictions.csv"); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False); vocab=load_vocab(str(__import__('pathlib').Path(a.checkpoint).with_name("vocab.json")))
    inv={v:k for k,v in vocab.items()}; maxlen=a.max_length or ck.get("max_length",256)
    model=Seq2Seq(len(vocab),ck["embedding_dim"],ck["hidden_dim"],vocab["<pad>"],ck.get("dropout",0.2)).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    pairs=read_pairs(a.data); ds=ReactionDataset(pairs,vocab,maxlen)
    loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False,collate_fn=lambda b:collate(b,vocab["<pad>"]))
    exact=0; n=0; valid=0; preds=[]
    for src,tgt,meta in loader:
        src=src.to(device)
        out=model.generate(src,vocab["<bos>"],vocab["<eos>"],maxlen,beam_size=a.beam_size)
        for j,item in enumerate(meta):
            _, gold, raw_src, raw_tgt, line=item
            pred=decode(out[j].tolist(),inv,vocab["<eos>"])
            match=pred.strip()==raw_tgt.strip(); exact+=int(match); n+=1
            ok,_=validate_deepsmiles(pred,False); valid+=int(ok)
            preds.append([line,raw_src,raw_tgt,pred,int(match),int(ok)])
    with open(a.output,"w",newline="",encoding="utf-8") as f:
        import csv
        w=csv.writer(f); w.writerow(["csv_row","product","reference_reactants","predicted_reactants","exact_match","valid_deepsmiles"]); w.writerows(preds)
    print(f"Examples: {n}; exact match: {exact/max(1,n):.4f}; generated DeepSMILES validity: {valid/max(1,n):.4f}")
    print(f"Predictions written to {a.output}")
if __name__=="__main__": main()
