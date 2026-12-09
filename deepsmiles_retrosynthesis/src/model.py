import torch
from torch import nn

class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, emb=256, hidden=512, pad_id=0, dropout=0.2):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(hidden*2, hidden)
        self.decoder = nn.GRU(emb + hidden*2, hidden, batch_first=True)
        self.attn_enc = nn.Linear(hidden*2, hidden, bias=False)
        self.attn_dec = nn.Linear(hidden, hidden, bias=False)
        self.attn_v = nn.Linear(hidden, 1, bias=False)
        self.out = nn.Linear(hidden + hidden*2 + emb, vocab_size)

    def encode(self, src):
        mask = src.ne(self.pad_id)
        emb = self.dropout(self.embedding(src))
        enc, h = self.encoder(emb)
        h0 = torch.tanh(self.bridge(torch.cat([h[-2], h[-1]], dim=-1))).unsqueeze(0)
        return enc, mask, h0

    def step(self, token, hidden, enc, mask):
        emb = self.dropout(self.embedding(token)).unsqueeze(1)
        q = self.attn_enc(enc) + self.attn_dec(hidden[-1]).unsqueeze(1)
        scores = self.attn_v(torch.tanh(q)).squeeze(-1).masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), enc)
        dec_in = torch.cat([emb, context], dim=-1)
        out, hidden = self.decoder(dec_in, hidden)
        logits = self.out(torch.cat([out, context, emb], dim=-1)).squeeze(1)
        return logits, hidden

    def forward(self, src, tgt):
        enc, mask, hidden = self.encode(src)
        logits = []
        for t in range(tgt.size(1)-1):
            step_logits, hidden = self.step(tgt[:,t], hidden, enc, mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_len=256, beam_size=1):
        # Batched greedy decode for beam_size=1. Beam search is handled per-example below.
        if beam_size <= 1:
            enc, mask, hidden = self.encode(src)
            token = torch.full((src.size(0),), bos_id, dtype=torch.long, device=src.device)
            result = []
            finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
            for _ in range(max_len):
                logits, hidden = self.step(token, hidden, enc, mask)
                token = logits.argmax(-1)
                token = torch.where(finished, torch.full_like(token, eos_id), token)
                result.append(token)
                finished |= token.eq(eos_id)
                if finished.all(): break
            return torch.stack(result, dim=1)
        outputs=[]
        for i in range(src.size(0)):
            outputs.append(self._beam_one(src[i:i+1], bos_id, eos_id, max_len, beam_size))
        maxl=max(x.numel() for x in outputs)
        padded=torch.full((len(outputs),maxl), self.pad_id, dtype=torch.long, device=src.device)
        for i,x in enumerate(outputs): padded[i,:x.numel()]=x
        return padded

    @torch.no_grad()
    def _beam_one(self, src, bos_id, eos_id, max_len, beam_size):
        enc, mask, h0 = self.encode(src)
        beams=[([bos_id], 0.0, h0, False)]
        for _ in range(max_len):
            candidates=[]
            for seq, score, hidden, done in beams:
                if done:
                    candidates.append((seq,score,hidden,done)); continue
                tok=torch.tensor([seq[-1]],device=src.device)
                logits, nh=self.step(tok,hidden,enc,mask)
                logp=torch.log_softmax(logits[0],dim=-1)
                vals, inds=torch.topk(logp, min(beam_size,logp.numel()))
                for val, idx in zip(vals.tolist(),inds.tolist()):
                    candidates.append((seq+[idx],score+val,nh,idx==eos_id))
            candidates.sort(key=lambda b: b[1]/(max(1,len(b[0])-1)**0.7),reverse=True)
            beams=candidates[:beam_size]
            if all(b[3] for b in beams): break
        best=max(beams,key=lambda b:b[1]/(max(1,len(b[0])-1)**0.7))[0]
        return torch.tensor(best[1:],device=src.device)
