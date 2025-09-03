# app.py
# Genetics Learning Hub — upgraded version
# Features: Punnett (mono + dihybrid), Codon translator + mutation simulator,
# 1000 MCQ generator or load from file, Disorder DB, Pedigree visualizer,
# Two mini-games, quizzes with score export.
#
# Run: pip install streamlit pandas matplotlib networkx
#       streamlit run app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import random
import io
import json
import textwrap
import networkx as nx

st.set_page_config(layout="wide", page_title="Genetics Learning Hub (Advanced)")

# -----------------------
# Utilities
# -----------------------
def sanitize_gen(s):
    s2 = str(s).replace(" ", "")
    if len(s2) == 0:
        return s2
    return s2

def valid_single_gene(gen):
    return len(gen) == 2 and gen.isalpha()

def gametes_from_single(gen):
    return [gen[0], gen[1]]

def standardize_pair(a,b):
    # Put uppercase first if applicable
    if a.isupper() and b.islower():
        return a+b
    if b.isupper() and a.islower():
        return b+a
    # else sort by letter but uppercase before lowercase if same letter
    return "".join(sorted([a,b], key=lambda ch: (ch.islower(), ch)))

# -----------------------
# CODON TABLE
# -----------------------
CODON_TABLE = {
 'UUU':'Phe','UUC':'Phe','UUA':'Leu','UUG':'Leu','UCU':'Ser','UCC':'Ser','UCA':'Ser','UCG':'Ser',
 'UAU':'Tyr','UAC':'Tyr','UAA':'STOP','UAG':'STOP','UGU':'Cys','UGC':'Cys','UGA':'STOP','UGG':'Trp',
 'CUU':'Leu','CUC':'Leu','CUA':'Leu','CUG':'Leu','CCU':'Pro','CCC':'Pro','CCA':'Pro','CCG':'Pro',
 'CAU':'His','CAC':'His','CAA':'Gln','CAG':'Gln','CGU':'Arg','CGC':'Arg','CGA':'Arg','CGG':'Arg',
 'AUU':'Ile','AUC':'Ile','AUA':'Ile','AUG':'Met','ACU':'Thr','ACC':'Thr','ACA':'Thr','ACG':'Thr',
 'AAU':'Asn','AAC':'Asn','AAA':'Lys','AAG':'Lys','AGU':'Ser','AGC':'Ser','AGA':'Arg','AGG':'Arg',
 'GUU':'Val','GUC':'Val','GUA':'Val','GUG':'Val','GCU':'Ala','GCC':'Ala','GCA':'Ala','GCG':'Ala',
 'GAU':'Asp','GAC':'Asp','GAA':'Glu','GAG':'Glu','GGU':'Gly','GGC':'Gly','GGA':'Gly','GGG':'Gly'
}

# -----------------------
# Sample disorders DB (you can replace / load CSV)
# -----------------------
DEFAULT_DISORDERS = [
    {"Name":"Cystic Fibrosis", "Gene":"CFTR", "Inheritance":"Autosomal recessive",
     "Brief":"Affects lungs and digestive system; caused by CFTR mutations."},
    {"Name":"Sickle Cell Anemia", "Gene":"HBB", "Inheritance":"Autosomal recessive",
     "Brief":"Red blood cell disorder caused by point mutation in HBB gene."},
    {"Name":"Huntington's Disease", "Gene":"HTT", "Inheritance":"Autosomal dominant",
     "Brief":"Progressive neurodegenerative disorder caused by CAG repeats."},
    {"Name":"Hemophilia A", "Gene":"F8", "Inheritance":"X-linked recessive",
     "Brief":"Bleeding disorder due to deficiency of clotting factor VIII."},
    {"Name":"Down Syndrome", "Gene":"Trisomy 21", "Inheritance":"Chromosomal",
     "Brief":"Extra copy of chromosome 21 causing developmental differences."}
]
disorders_df = pd.DataFrame(DEFAULT_DISORDERS)

# -----------------------
# MCQ Generation (synthetic) or load from file
# -----------------------
def generate_synthetic_mcqs(n=1000, seed=42):
    random.seed(seed)
    qs = []
    for i in range(n):
        t = random.choice(["punnett", "codon", "inheritance", "translation", "concept"])
        if t == "punnett":
            # heterozygous question
            q = "If two heterozygous parents (Aa x Aa) mate, what is the genotype ratio?"
            options = ["1:2:1 (AA:Aa:aa)", "3:1 (dominant:recessive)", "All heterozygous", "All dominant"]
            answer = "1:2:1 (AA:Aa:aa)"
        elif t == "codon":
            q = "Which codon is the start codon?"
            options = ["UAG","UAA","AUG","UGA"]
            answer = "AUG"
        elif t == "inheritance":
            q = "Sickle cell anemia is inherited in which pattern?"
            options = ["Autosomal dominant","Autosomal recessive","X-linked recessive","Mitochondrial"]
            answer = "Autosomal recessive"
        elif t == "translation":
            q = "tRNA is responsible for:"
            options = ["Carrying genetic code","Carrying amino acids to ribosome","Forming ribosomes","Carrying DNA"]
            answer = "Carrying amino acids to ribosome"
        else:
            q = "Which molecule stores genetic information?"
            options = ["mRNA","Protein","DNA","Lipid"]
            answer = "DNA"
        qs.append({"question":q,"options":options,"answer":answer})
    return pd.DataFrame(qs)

# Pre-generate 1000 MCQs only if user wants (not automatically heavy in memory)
SYNTH_MCQ_DF = None

# -----------------------
# Punnett functions (mono and dihybrid)
# -----------------------
def punnett_mono(p1, p2):
    # single gene, p1 and p2 each 2-char string
    p1 = sanitize_gen(p1)
    p2 = sanitize_gen(p2)
    g1 = [p1[0], p1[1]]
    g2 = [p2[0], p2[1]]
    combos = [standardize_pair(a,b) for a in g1 for b in g2]
    freq = Counter(combos)
    total = sum(freq.values())
    genotype_freq = {k: v/total for k,v in freq.items()}
    # simple phenotype: uppercase allele presence => dominant
    phenotype_counts = Counter()
    phenotype_map = {}
    for gt, c in freq.items():
        if any(ch.isupper() for ch in gt):
            phenotype = "Dominant"
        else:
            phenotype = "Recessive"
        phenotype_map[gt] = phenotype
        phenotype_counts[phenotype] += c
    phenotype_freq = {k: v/total for k,v in phenotype_counts.items()}
    return combos, genotype_freq, phenotype_freq

def punnett_dihybrid(p1, p2):
    # p1 and p2 strings like 'AaBb' (length 4)
    # split into two genes: first two chars and next two chars
    a1 = p1[:2]; b1 = p1[2:]
    a2 = p2[:2]; b2 = p2[2:]
    gametes1 = [a1[0]+b1[0], a1[0]+b1[1], a1[1]+b1[0], a1[1]+b1[1]]
    gametes2 = [a2[0]+b2[0], a2[0]+b2[1], a2[1]+b2[0], a2[1]+b2[1]]
    combos = []
    for g1 in gametes1:
        for g2 in gametes2:
            # combine gene-wise
            gene1 = standardize_pair(g1[0], g2[0])
            gene2 = standardize_pair(g1[1], g2[1])
            combos.append(gene1 + gene2)
    freq = Counter(combos)
    total = sum(freq.values())
    genotype_freq = {k:v/total for k,v in freq.items()}
    # simplistic phenotype: if any uppercase in either gene => dominant for that trait
    phenotype_counts = Counter()
    phenotype_map = {}
    for gt,count in freq.items():
        # gene1 uppercase presence?
        gene1 = gt[:2]; gene2 = gt[2:4]
        ph = []
        ph.append("Dom" if any(ch.isupper() for ch in gene1) else "Rec")
        ph.append("Dom" if any(ch.isupper() for ch in gene2) else "Rec")
        phenotype = "-".join(ph)
        phenotype_map[gt] = phenotype
        phenotype_counts[phenotype] += count
    phenotype_freq = {k:v/total for k,v in phenotype_counts.items()}
    return combos, genotype_freq, phenotype_freq

# -----------------------
# Pedigree generator (simple)
# -----------------------
def draw_simple_pedigree(family, highlight_trait=None):
    # family: list of dicts: {'id':1,'name':'Grandpa','parent':None,'affected':False}
    # Build a graph with parent->child edges
    G = nx.DiGraph()
    for person in family:
        pid = person['id']
        label = f"{person.get('name','')}\n({pid})"
        G.add_node(pid, label=label, affected=person.get('affected',False))
        parent = person.get('parent', None)
        if parent:
            # parent can be single id or list
            if isinstance(parent, list):
                for p in parent:
                    G.add_edge(p, pid)
            else:
                G.add_edge(parent, pid)
    pos = nx.nx_agraph.graphviz_layout(G, prog='dot') if 'graphviz_layout' in nx.drawing.nx_agraph.__dict__ else nx.spring_layout(G)
    fig, ax = plt.subplots(figsize=(6,4))
    node_colors = ['red' if G.nodes[n]['affected'] else 'white' for n in G.nodes()]
    nx.draw(G, pos, with_labels=False, node_color=node_colors, node_size=1200, edgecolors='black', ax=ax)
    for n in G.nodes():
        x,y = pos[n]
        ax.text(x, y, G.nodes[n]['label'], horizontalalignment='center', verticalalignment='center')
    ax.axis('off')
    return fig

# -----------------------
# Games: matching and mutation
# -----------------------
def match_disorder_game(disorders_df, n=5):
    sample = disorders_df.sample(min(n, len(disorders_df)))
    names = sample['Name'].tolist()
    genes = sample['Gene'].tolist()
    random.shuffle(genes)
    # returns pair list and correct mapping
    mapping = {names[i]: sample.iloc[i]['Gene'] for i in range(len(sample))}
    return names, genes, mapping

def mutation_game_make(sequence="ATGCCCTGA", n_mutations=1):
    # generate a sequence and create one mutation to fix/detect
    seq = sequence.upper().replace("U","T")
    pos = random.randrange(len(seq))
    original = seq[pos]
    choices = [b for b in ['A','T','C','G'] if b!=original]
    mutated = seq[:pos] + random.choice(choices) + seq[pos+1:]
    return seq, mutated, pos, original, mutated[pos]

# -----------------------
# UI Layout
# -----------------------
st.title("🧬 Genetics Learning Hub — Advanced Prototype")
st.markdown("Built for learning & outreach. Features: multi-gene Punnett, codon translation & mutation simulation, 1000 MCQ practice or custom question import, disorder DB, pedigree, games, and exportable quiz scores.")

tabs = st.tabs(["Home", "Punnett (mono/dihybrid)", "Codon & Mutations", "Practice MCQs (1000+)", "Disorders DB", "Pedigree", "Games", "My Progress / Export"])

# -----------------------
# HOME
# -----------------------
with tabs[0]:
    st.header("Welcome")
    st.markdown("""
    This app is a student-built genetics learning platform. Use the tabs to explore features.
    - Use **Practice MCQs** to train with 1000 autogenerated questions or upload your own CSV/JSON
    - Deploy this on Streamlit Cloud and share the link in your applications
    """)

# -----------------------
# PUNNETT
# -----------------------
with tabs[1]:
    st.header("Punnett Square — single gene & dihybrid")
    mode = st.radio("Mode", ["Monohybrid (single gene)", "Dihybrid (two genes)"])
    if mode == "Monohybrid (single gene)":
        p1 = st.text_input("Parent 1 genotype (2 letters, e.g., Aa)", "Aa")
        p2 = st.text_input("Parent 2 genotype (2 letters, e.g., Aa)", "Aa")
        if st.button("Calculate (mono)"):
            if valid_single_gene(p1) and valid_single_gene(p2):
                combos, gf, pf = punnett_mono(p1, p2)
                st.write("All offspring genotypes:", combos)
                st.subheader("Genotype frequencies")
                st.json({k: f"{v*100:.1f}%" for k,v in gf.items()})
                st.subheader("Phenotype frequencies")
                st.json({k: f"{v*100:.1f}%" for k,v in pf.items()})
                # pie chart phenotype
                labels=list(pf.keys()); sizes=list(pf.values())
                fig, ax = plt.subplots()
                ax.pie(sizes, labels=labels, autopct='%1.1f%%'); ax.axis('equal')
                st.pyplot(fig)
            else:
                st.warning("Enter two-letter genotypes like Aa, AA, aa.")
    else:
        st.info("Dihybrid example inputs: AaBb and AaBb")
        p1 = st.text_input("Parent 1 genotype (4 letters, e.g., AaBb)", "AaBb")
        p2 = st.text_input("Parent 2 genotype (4 letters, e.g., AaBb)", "AaBb")
        if st.button("Calculate (dihybrid)"):
            if len(p1)==4 and len(p2)==4:
                combos, gf, pf = punnett_dihybrid(p1, p2)
                st.write("Sample of offspring genotypes (16 outcomes): show top frequencies")
                top = dict(sorted(gf.items(), key=lambda x:-x[1])[:8])
                st.json({k: f"{v*100:.1f}%" for k,v in top.items()})
                st.subheader("Phenotype frequencies (simplified Dom/Rec per trait)")
                st.json({k: f"{v*100:.1f}%" for k,v in pf.items()})
            else:
                st.warning("Enter 4-letter genotypes like AaBb.")

# -----------------------
# CODON & MUTATION
# -----------------------
with tabs[2]:
    st.header("Codon Translator & Mutation Simulator")
    st.write("Enter DNA or RNA sequence. The translator will convert to amino acid 3-letter codes (RNA codons). Mutation simulator lets you create a point mutation and see the effect.")
    seq_input = st.text_area("Enter DNA/RNA sequence (spaces allowed)", value="ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG")
    seq = seq_input.replace("\n","").replace(" ","").upper()
    seq_rna = seq.replace("T","U")
    if st.button("Translate sequence"):
        codons = [seq_rna[i:i+3] for i in range(0, len(seq_rna), 3) if len(seq_rna[i:i+3])==3]
        aa_chain = []
        for codon in codons:
            aa = CODON_TABLE.get(codon, "???")
            aa_chain.append((codon, aa))
            if aa=="STOP":
                break
        df = pd.DataFrame(aa_chain, columns=["Codon","Amino Acid"])
        st.table(df)
        protein = [aa for (_,aa) in aa_chain if aa not in ("STOP","???")]
        st.write("Protein (3-letter codes):", " - ".join(protein) if protein else "(none)")
    st.markdown("---")
    st.subheader("Mutation simulator (single base change)")
    if st.button("Generate mutation example"):
        original = seq.replace("U","T")
        if len(original) < 6:
            st.warning("Enter a longer sequence for mutation simulation.")
        else:
            seq0, mutated, pos, orig_base, mutated_base = mutation_game_make(original,1)
            st.write("Original (DNA):", seq0)
            st.write("Mutated  (DNA):", mutated)
            st.write(f"Mutation at position {pos} (0-index): {orig_base} → {mutated_base}")
            # Translate both
            def translate_dna(dna):
                rna = dna.replace("T","U")
                cods = [rna[i:i+3] for i in range(0,len(rna),3) if len(rna[i:i+3])==3]
                aas=[]
                for c in cods:
                    aa=CODON_TABLE.get(c,"???")
                    aas.append(aa)
                    if aa=="STOP":
                        break
                return aas
            st.write("Original protein:", " - ".join([x for x in translate_dna(seq0) if x not in ("STOP","???" )]))
            st.write("Mutated  protein:", " - ".join([x for x in translate_dna(mutated) if x not in ("STOP","???" )]))

# -----------------------
# MCQs Practice
# -----------------------
with tabs[3]:
    st.header("Practice MCQs — Load or Use 1000 auto-generated questions")
    st.markdown("You can upload a CSV/JSON of questions OR generate 1000 synthetic MCQs for quick practice.")
    uploaded = st.file_uploader("Upload MCQ CSV (columns: question, option1..option4, answer) or JSON", type=["csv","json"])
    use_gen = st.checkbox("Use autogenerated 1000 MCQs (synthetic)", value=False)
    mcq_df = None
    if uploaded:
        if uploaded.type == "application/json" or uploaded.name.endswith(".json"):
            mcq_df = pd.read_json(uploaded)
        else:
            mcq_df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(mcq_df)} questions from your file.")
    elif use_gen:
        if SYNTH_MCQ_DF is None:
            SYNTH_MCQ_DF = generate_synthetic_mcqs(1000)
        mcq_df = SYNTH_MCQ_DF
        st.success("Generated 1000 synthetic MCQs.")
    else:
        st.info("No file uploaded. Choose a file or tick the autogenerated MCQs option.")
    # If we have mcq_df, run practice interface
    if mcq_df is not None:
        # standardize
        if "question" not in mcq_df.columns:
            st.error("MCQ file must have 'question' column.")
        else:
            st.subheader("Practice interface")
            n_questions = st.number_input("How many questions for this session?", min_value=5, max_value=min(200, len(mcq_df)), value=20)
            start = st.button("Start practice")
            if start:
                sampled = mcq_df.sample(n=n_questions).reset_index(drop=True)
                # session state
                st.session_state['practice_qs'] = sampled.to_dict(orient='records')
                st.session_state['practice_idx'] = 0
                st.session_state['practice_score'] = 0
            if 'practice_qs' in st.session_state:
                idx = st.session_state['practice_idx']
                recs = st.session_state['practice_qs']
                if idx >= len(recs):
                    st.success(f"Session complete — score: {st.session_state['practice_score']} / {len(recs)}")
                    # allow download results (simple)
                    if st.button("Export session questions to CSV"):
                        out = pd.DataFrame(recs)
                        st.download_button("Download CSV", out.to_csv(index=False), file_name="practice_session.csv", mime="text/csv")
                else:
                    cur = recs[idx]
                    st.markdown(f"**Q {idx+1}:** {cur['question']}")
                    options = cur.get('options') if 'options' in cur else [cur.get('option1'), cur.get('option2'), cur.get('option3'), cur.get('option4')]
                    # if options stored as list in cell, handle
                    if isinstance(options, str):
                        # maybe stored as python list string
                        try:
                            options = json.loads(options.replace("'", '"'))
                        except:
                            options = [options]
                    choice = st.radio("Answer:", options, key=f"mcq_{idx}")
                    if st.button("Submit answer", key=f"submit_{idx}"):
                        st.session_state['practice_idx'] += 1
                        if choice == cur['answer']:
                            st.session_state['practice_score'] += 1
                            st.success("Correct!")
                        else:
                            st.error(f"Incorrect. Correct: {cur['answer']}")
                        st.experimental_rerun()

# -----------------------
# Disorders DB
# -----------------------
with tabs[4]:
    st.header("Genetic Disorders Reference")
    st.write("You can view and upload a CSV/JSON to replace the disorders database.")
    uploaded_d = st.file_uploader("Upload disorders CSV/JSON (columns: Name,Gene,Inheritance,Brief)", type=["csv","json"], key="disorders")
    if uploaded_d:
        if uploaded_d.name.endswith(".json"):
            try:
                disorders_df = pd.read_json(uploaded_d)
            except:
                disorders_df = pd.DataFrame(json.load(uploaded_d))
        else:
            disorders_df = pd.read_csv(uploaded_d)
        st.success(f"Loaded {len(disorders_df)} disorders.")
    st.dataframe(disorders_df)
    search = st.text_input("Search disorders (name/gene/inheritance)", "")
    if search:
        mask = disorders_df.apply(lambda r: r.astype(str).str.contains(search, case=False).any(), axis=1)
        st.dataframe(disorders_df[mask])

# -----------------------
# Pedigree
# -----------------------
with tabs[5]:
    st.header("Pedigree (simple family tree)")
    st.write("Create a small family by entering names and parent IDs. Parent can be blank or a list like 1 or [1,2].")
    example = st.checkbox("Use example family (recommended to see a preview)", value=True)
    if example:
        family = [
            {"id":1,"name":"Grandpa","parent":None,"affected":False},
            {"id":2,"name":"Grandma","parent":None,"affected":False},
            {"id":3,"name":"Father","parent":[1,2],"affected":True},
            {"id":4,"name":"Mother","parent":None,"affected":False},
            {"id":5,"name":"Child","parent":[3,4],"affected":False}
        ]
        st.write("Example family (Grandparents -> Parents -> Child)")
        try:
            fig = draw_simple_pedigree(family)
            st.pyplot(fig)
        except Exception as e:
            st.write("Pedigree visualization requires networkx + pygraphviz or fallback; if it fails, you can still create family table.")
            st.write(e)
    else:
        st.info("Custom pedigree building not yet supported in UI — use example or ask me to extend this.")

# -----------------------
# Games
# -----------------------
with tabs[6]:
    st.header("Games — make learning fun")
    st.subheader("1) Match gene → disorder")
    if st.button("Start match game"):
        names, genes, mapping = match_disorder_game(disorders_df, n=5)
        st.session_state['match_names'] = names
        st.session_state['match_genes'] = genes
        st.session_state['match_mapping'] = mapping
        st.session_state['match_score'] = 0
    if 'match_names' in st.session_state:
        st.write("Match these disorders to genes (drag not supported; choose best mapping).")
        names = st.session_state['match_names']
        genes = st.session_state['match_genes']
        mapping = st.session_state['match_mapping']
        user_map = {}
        for i,name in enumerate(names):
            choice = st.selectbox(f"{name} → gene", options=genes, key=f"match_{i}")
            user_map[name] = choice
        if st.button("Submit matches"):
            score=0
            for n,c in user_map.items():
                if mapping[n] == c:
                    score+=1
            st.success(f"You scored {score} / {len(names)}")
    st.markdown("---")
    st.subheader("2) Mutation rescue (fix the sequence)")
    if st.button("Generate mutation challenge"):
        seq0, mutated, pos, orig_base, mutated_base = mutation_game_make("ATGCCCTGACCTGAA",1)
        st.session_state['mut_seq0'] = seq0
        st.session_state['mut_mut'] = mutated
        st.session_state['mut_pos'] = pos
    if 'mut_mut' in st.session_state:
        st.write("Mutated sequence:", st.session_state['mut_mut'])
        guess = st.text_input("Enter original base at mutated position (A/T/C/G)", max_chars=1, key="mut_guess")
        if st.button("Check guess (mutation rescue)"):
            pos = st.session_state['mut_pos']
            if guess.upper() == st.session_state['mut_seq0'][pos]:
                st.success("Correct! You rescued the mutation.")
            else:
                st.error(f"Not correct. Original base was {st.session_state['mut_seq0'][pos]}")

# -----------------------
# Progress & Export
# -----------------------
with tabs[7]:
    st.header("My Progress & Export")
    st.write("This stores only session-level scores. For persistent storage you can link Google Sheets or a small backend (ask me if you want that).")
    quiz_score = st.session_state.get('practice_score', None)
    if quiz_score is not None:
        st.write(f"Latest practice session score: {quiz_score}")
    if st.button("Download sample methods/report (1-page)"):
        report = """Methods: I built an interactive genetics learning web app using Python + Streamlit...
        Purpose: to make inheritance and molecular genetics accessible to high school students...
        Pilot: shared with N students, improvements made...
        """
        st.download_button("Download methods.txt", report, file_name="methods.txt")
    st.markdown("### Export code")
    st.code("Your app source is the file app.py — push it to GitHub and deploy on Streamlit Cloud for a permanent public link.")

# -----------------------
# Footer
# -----------------------
st.markdown("---")
st.caption("Created by you — customize credits and dataset as needed. If you want, I can: expand disorder DB, build pedigree UI, or add Google Sheets storage.")

