import numpy as np
import string

class word2vec:
    def __init__(self, dim, window, lr, neg_samples, epochs):
        self.dim = dim
        self.window = window
        self.lr = lr
        self.neg_samples = neg_samples
        self.epochs = epochs
        self.w2i = {}
        self.i2w = {}
        self.W_center = None
        self.W_ctx = None
        self.neg_probs = []
        self.vocab_size = 0

    def _sigmoid(self, x):
        x = np.clip(x, -10, 10)
        return 1 / (1 + np.exp(-x))

    def _prepare(self, text):
        tr = str.maketrans('', '', string.punctuation + '\u2018\u2019\u201c\u201d\u2014\u2013')
        words = text.lower().translate(tr).split()
        words = [w for w in words if len(w) > 1]
        vocab = list(set(words))
        self.vocab_size = len(vocab)
        self.w2i = {w: i for i, w in enumerate(vocab)}
        self.i2w = {i: w for i, w in enumerate(vocab)}
        print(f"vocab: {self.vocab_size} words, {len(words)} tokens total")

        pairs = []
        for pos, w in enumerate(words):
            ci = self.w2i[w]
            lo = max(0, pos - self.window)
            hi = min(len(words), pos + self.window + 1)
            for ctx_pos in range(lo, hi):
                if pos != ctx_pos:
                    pairs.append((ci, self.w2i[words[ctx_pos]]))

        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        total = len(words)
        self.neg_probs = [counts[self.i2w[i]] / total for i in range(self.vocab_size)]
        print(f"{len(pairs)} training pairs")
        return pairs

    def train(self, text):
        pairs = self._prepare(text)
        self.W_center = np.random.uniform(-0.1, 0.1, (self.vocab_size, self.dim))
        self.W_ctx = np.random.uniform(-0.1, 0.1, (self.vocab_size, self.dim))

        for ep in range(self.epochs):
            loss = 0
            for ci, ctx_i in pairs:
                neg_ix = np.random.choice(
                    self.vocab_size, size=self.neg_samples,
                    p=self.neg_probs, replace=True
                )
                vc = self.W_center[ci]
                vctx = self.W_ctx[ctx_i]
                vneg = self.W_ctx[neg_ix]
                pos_score = self._sigmoid(np.dot(vctx, vc))
                neg_scores = self._sigmoid(np.dot(vneg, vc))
                loss -= np.log(pos_score) + np.sum(np.log(1 -neg_scores))
                err_pos = pos_score - 1
                err_neg = neg_scores

                grad_ctx = err_pos * vc
                grad_neg = np.outer(err_neg, vc)
                grad_center = err_pos * vctx + np.dot(err_neg, vneg)

                self.W_ctx[ctx_i] -= self.lr * grad_ctx
                self.W_ctx[neg_ix] -= self.lr * grad_neg
                self.W_center[ci] -= self.lr * grad_center
            print(f"ep {ep} loss={loss:.4f}")

        print(f"done, final loss={loss:.4f}")

    def most_similar(self, word, n=3):
        word = word.lower()
        if word not in self.w2i:
            print(f"{word} not in vocabulary")
            return []

        idx = self.w2i[word]
        vec = self.W_center[idx]
        norm = np.linalg.norm(vec)

        sims = []
        for i in range(self.vocab_size):
            if i == idx:
                continue
            other = self.W_center[i]
            d = np.linalg.norm(other)
            if norm == 0 or d == 0:
                cos = 0.0
            else:
                cos = np.dot(vec, other)/ (norm * d)
            sims.append((self.i2w[i], cos))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:n]

if __name__ == "__main__":
    with open("alice.txt") as f:
        corpus = f.read()

    m = word2vec(dim=50, window=5, lr=0.02, neg_samples=5, epochs=5)
    m.train(corpus)

    for w in ["rabbit", "cat", "hatter"]:
        print(f"{w}")
        for sim_w, score in m.most_similar(w, n=5):
            print(f"{sim_w}: {score:}")
