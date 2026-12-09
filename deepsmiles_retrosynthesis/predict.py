import argparse, torch
from src.data import load_vocab, split_product, encode
from src.model import Seq2Seq
from evaluate import decode

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--product",required=True)
    p.add_argument("--beam-size",type=int,default=5); p.add_argument("--max-length",type=int,default=None); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import os
    folder=os.path.dirname(a.checkpoint) or "."
    vocab=load_vocab(os.path.join(folder,"vocab.json")); inv={v:k for k,v in vocab.items()}
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False)
    model=Seq2Seq(len(vocab),ck["embedding_dim"],ck["hidden_dim"],vocab["<pad>"],ck.get("dropout",0.2)).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    x=torch.tensor([encode(split_product(a.product),vocab,ck.get("max_length",256))],device=device)
    out=model.generate(x,vocab["<bos>"],vocab["<eos>"],a.max_length or ck.get("max_length",256),a.beam_size)
    print(decode(out[0].tolist(),inv,vocab["<eos>"]))
if __name__=="__main__": main()
