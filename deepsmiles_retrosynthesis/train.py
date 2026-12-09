import argparse, os, time, csv, json
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.data import read_pairs, build_vocab, ReactionDataset, collate, save_vocab, load_vocab
from src.model import Seq2Seq

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True); p.add_argument("--val",required=True); p.add_argument("--output-dir",default="artifacts")
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--embedding-dim",type=int,default=256); p.add_argument("--hidden-dim",type=int,default=512)
    p.add_argument("--max-length",type=int,default=256); p.add_argument("--patience",type=int,default=4)
    p.add_argument("--max-hours",type=float,default=10.5); p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--dropout",type=float,default=0.2); p.add_argument("--num-workers",type=int,default=0)
    p.add_argument("--resume",default=None); p.add_argument("--min-freq",type=int,default=1)
    a=p.parse_args(); os.makedirs(a.output_dir,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cuda": torch.backends.cudnn.benchmark=True
    print(f"Device: {device}; CUDA: {torch.cuda.is_available()}",flush=True)
    train_pairs=read_pairs(a.train); val_pairs=read_pairs(a.val)
    if not train_pairs or not val_pairs: raise SystemExit("Train and validation CSVs must each contain product/reactant rows.")
    vocab_path=os.path.join(a.output_dir,"vocab.json")
    if a.resume:
        vocab=load_vocab(vocab_path)
    else:
        vocab=build_vocab([train_pairs],a.min_freq); save_vocab(vocab,vocab_path)
    tr=ReactionDataset(train_pairs,vocab,a.max_length); va=ReactionDataset(val_pairs,vocab,a.max_length)
    train_loader=DataLoader(tr,batch_size=a.batch_size,shuffle=True,collate_fn=lambda b:collate(b,vocab["<pad>"]),num_workers=a.num_workers,pin_memory=device.type=="cuda")
    val_loader=DataLoader(va,batch_size=a.batch_size,shuffle=False,collate_fn=lambda b:collate(b,vocab["<pad>"]),num_workers=a.num_workers,pin_memory=device.type=="cuda")
    model=Seq2Seq(len(vocab),a.embedding_dim,a.hidden_dim,vocab["<pad>"],a.dropout).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    criterion=nn.CrossEntropyLoss(ignore_index=vocab["<pad>"])
    scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda"))
    start_epoch=0; best=float("inf"); stale=0
    if a.resume:
        ck=torch.load(a.resume,map_location=device,weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_epoch=ck["epoch"]+1; best=ck.get("best_val",best); stale=ck.get("stale",0)
        if "scaler" in ck: scaler.load_state_dict(ck["scaler"])
        print(f"Resuming from epoch {start_epoch+1}",flush=True)
    log_path=os.path.join(a.output_dir,"training_log.csv")
    if not os.path.exists(log_path) or not a.resume:
        with open(log_path,"w",newline="") as f: csv.writer(f).writerow(["epoch","train_loss","val_loss","seconds","best_val"])
    deadline=time.monotonic()+a.max_hours*3600
    for epoch in range(start_epoch,a.epochs):
        if time.monotonic()>=deadline: print("Time budget reached before epoch; stopping.",flush=True); break
        t0=time.monotonic(); model.train(); total=0; denom=0
        bar=tqdm(train_loader,desc=f"Epoch {epoch+1}/{a.epochs} train",leave=True)
        for src,tgt,_ in bar:
            src,tgt=src.to(device,non_blocking=True),tgt.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=(device.type=="cuda")):
                logits=model(src,tgt)
                loss=criterion(logits.reshape(-1,logits.size(-1)),tgt[:,1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update()
            n=tgt[:,1:].ne(vocab["<pad>"]).sum().item(); total+=loss.item()*n; denom+=n
            bar.set_postfix(loss=f"{total/max(1,denom):.4f}")
            if time.monotonic()>=deadline: break
        train_loss=total/max(1,denom)
        model.eval(); vtotal=0; vdenom=0
        with torch.no_grad():
            for src,tgt,_ in tqdm(val_loader,desc=f"Epoch {epoch+1} val",leave=False):
                src,tgt=src.to(device),tgt.to(device)
                with torch.autocast(device_type=device.type,enabled=(device.type=="cuda")):
                    logits=model(src,tgt); loss=criterion(logits.reshape(-1,logits.size(-1)),tgt[:,1:].reshape(-1))
                n=tgt[:,1:].ne(vocab["<pad>"]).sum().item(); vtotal+=loss.item()*n; vdenom+=n
        val_loss=vtotal/max(1,vdenom); secs=time.monotonic()-t0
        improved=val_loss<best
        if improved: best=val_loss; stale=0
        else: stale+=1
        state={"epoch":epoch,"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"best_val":best,"stale":stale,
               "vocab_size":len(vocab),"embedding_dim":a.embedding_dim,"hidden_dim":a.hidden_dim,"max_length":a.max_length,"dropout":a.dropout}
        torch.save(state,os.path.join(a.output_dir,"latest.pt"))
        if improved: torch.save(state,os.path.join(a.output_dir,"best.pt"))
        with open(log_path,"a",newline="") as f: csv.writer(f).writerow([epoch+1,train_loss,val_loss,secs,best])
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} time={secs:.1f}s best={best:.4f}",flush=True)
        if stale>=a.patience: print("Early stopping: validation loss did not improve.",flush=True); break
        if time.monotonic()>=deadline: print("Time budget reached; stopping after checkpoint.",flush=True); break
    print(f"Checkpoints and logs saved in: {a.output_dir}",flush=True)
if __name__=="__main__": main()
