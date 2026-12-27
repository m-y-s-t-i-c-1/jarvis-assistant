"""
Router de Cereri — Clasificare Euristică Locală (Task 6.4)

Decide, ÎNAINTE de orice apel API, în ce categorie se încadrează o cerere
a lui Vasea, ca main.py să știe cărui provider să i-o trimită întâi:

    "unelte"      -> cererea pare să aibă nevoie de o unealtă reală
                      (control sistem, ecran, git, calendar, hardware,
                      vreme, căutare) -> trebuie neapărat Gemini, pentru
                      că tool-calling-ul e legat de formatul lui nativ.
    "cod"         -> întrebare tehnică / de programare, fără unealtă
                      -> NVIDIA (cheia dedicată de coding)
    "conversatie" -> orice altceva, chat/cunoștințe generale
                      -> NVIDIA (cheile dedicate de conversație)

IMPORTANT: e o euristică pe cuvinte cheie, gratuită și instantă, NU un
clasificator AI — deci va greși ocazional (fals negativ/pozitiv). Dacă
observi routări greșite frecvente, extinde listele de mai jos sau spune-mi
să trecem la clasificare printr-un apel LLM rapid.
"""

import re
import unicodedata

# Cuvinte care indică nevoie de o unealtă reală (control sistem, ecran,
# git, calendar, hardware, vreme, căutare) — dacă apar, mergem direct pe
# Gemini, care e singurul cu tool-calling funcțional în acest proiect.
CUVINTE_UNELTE = (
    # ecran / vedere / control
    "ecran", "ecranul", "screenshot", "captur*", "click", "apasă", "apasa",
    "mută mouse", "muta mouse", "tastează", "tasteaza", "deruleaza", "derulează",
    # aplicații / sistem
    "deschide", "lansează", "lanseaza", "pornește", "porneste",
    "oprește", "opreste", "închide aplicația", "inchide aplicatia",
    "volum", "luminozitate", "mute",
    # info sistem / hardware
    "cpu", "ram", "memorie ram", "spațiu pe disc", "spatiu pe disc",
    "temperatura", "procese active", "uptime",
    # dezvoltare / git
    "git", "commit", "fa push", "da push", "dai push", "faci push", "push pe",
    "impinge*", "pe github", "branch", "ramur*", "stash", "server http", "vs code",
    "vscode",
    # calendar
    "calendar", "eveniment", "programează", "programeaza", "programat",
    "întâlnire", "intalnire", "sedint*", "de facut azi", "de facut maine",
    "de facut saptamana",
    # externe
    "vremea", "vreme e", "prognoza", "caută pe internet", "cauta pe internet",
    # timp
    "ce oră", "ce ora", "ce dată", "ce data", "cât e ceasul", "cat e ceasul",
    # FIX: formulările foarte comune "cât e ora", "ce zi e azi", "în ce lună
    # suntem", "data de azi" nu erau în listă -> mergeau pe NVIDIA (fără
    # unelte), care nu poate afla ora/data reală. get_ora_curenta acoperă
    # oră, dată, zi a săptămânii și lună, deci toate trebuie rutate pe Gemini.
    "cât e ora", "cat e ora", "cât este ora", "cat este ora",
    "cât e ceasul", "cât este ceasul", "cat este ceasul",
    "ora exactă", "ora exacta", "ora curentă", "ora curenta",
    "ce zi", "în ce zi", "in ce zi", "ziua de azi", "ziua curentă", "ziua curenta",
    "ce lună", "ce luna", "în ce lună", "in ce luna", "în ce luna",
    # FIX: „ce an e" / „în ce an suntem" cădeau pe NVIDIA (fără unelte), care inventează anul.
    "ce an", "în ce an", "in ce an", "anul curent",
    "data de azi", "data de astăzi", "data de astazi", "data curentă", "data curenta",
    "care e data", "care este data",
    # joburi fundal
    # „job" simplu e prea general (loc de muncă) -> doar formele legate de joburile din fundal
    "jobul*", "joburi*", "job in fundal", "status job", "rulează în fundal", "ruleaza in fundal", "in fundal",
    # FIX: întrebări de info sistem care au unealtă (ruleaza_comanda_info:
    # lista_fisiere, info_retea, info_sistem, utilizator_curent, procese_active)
    # dar nu conțineau niciun cuvânt-cheie -> mergeau pe NVIDIA, fără unelte.
    "fisier*", "fișier*", "director*", "folder*", "adres* ip", "adres* mea ip", "ip-ul", "ipul", "ip meu", "ip local", "ip public", "kernel",
    "retea*", "rețea*", "procese", "procesele", "pe sistem", "versiune* de kernel",
    "versiune* de linux", "versiune* de sistem", "versiune* de os",
    "utilizatorul curent", "in terminal", "scrie text",
    # FIX: forme flexionate românești (\"*\" = orice terminație). Înainte \"volumul\",
    # \"calendarul\", \"luminozitatea\", \"procesorul\", \"temperatură\" cădeau pe
    # \"conversatie\" (NVIDIA, fără unelte) și Jarvis nu putea acționa.
    "volum*", "luminozitat*", "temperatur*", "calendar*", "eveniment*",
    "procesor*", "ecran*", "sunet*", "prognoz*", "plou*", "vremea",
    "spati* pe disc", "pe disc", "spati* liber*", "spati* mai am", "memori* ram", "memori* liber*",
    "cat de incarcat", "cat de cald", "cat de incet", "serverul", "commit*",
    # FIX: cereri care au unealtă dar cădeau pe NVIDIA (fără unelte) -> răspunsuri inventate.
    "vreme", "cauta pe google", "cauta pe web", "cauta pe net", "cauta pe internet",
    "mai tare", "mai incet", "mai luminos", "mai intunecat",
    "cata memorie", "memoria ocupata", "memoria sistem*", "cat de plin*", "stocare",
    # FIX: cauta_web e descrisă ca „caută X", dar doar „caută pe internet/web/google" ajungea la Gemini.
)

# „caută X" e o cerere de căutare doar ca imperativ la începutul mesajului sau cu un complement clar;
# „cum se caută într-o listă" e o întrebare de cod.
_PATTERN_CAUTA = re.compile(
    r"^\W*(?:(?:jarvis|te rog)\W+)*(?:cauta|scrie)(?!\w)|(?<!\w)(?:cauta-mi|cauta (?:ceva|despre)|sa cauti)(?!\w)"
)

# Cuvinte care indică o întrebare tehnică / de cod (fără unealtă)
CUVINTE_COD = (
    "cod", "codul", "funcție", "functie", "funcția", "functia",
    "bug", "eroare", "debug", "exceptie", "excepție", "traceback",
    "python", "javascript", "typescript", "java", "c++", "c#", "sql",
    "algoritm", "clasă", "clasa", "variabilă", "variabila",
    "compilare", "compileaza", "compilează", "sintaxă", "sintaxa",
    "api", "backend", "frontend", "regex", "librărie", "libraria",
    "biblioteca", "framework", "refactor", "optimizează", "optimizeaza",
)


def _fara_diacritice(t: str) -> str:
    """ă,â,î,ș,ț -> a,a,i,s,t (și ş/ţ cu sedilă), ca \"temperatură\" == \"temperatura\"."""
    return "".join(
        c for c in unicodedata.normalize("NFD", t.lower())
        if unicodedata.category(c) != "Mn"
    )


def _contine_expresie(text_lower: str, expresii: tuple) -> bool:
    """
    FIX: înainte se folosea `cuvant in text_lower` (substring), deci "ram"
    se potrivea în "program", "git" în "legitim", "api" în "capital",
    "cod" în "decodare", "mute" în "minute", "job" în "jobenii" etc. —
    cereri banale erau trimise greșit pe Gemini/NVIDIA. Acum cerem
    limite de cuvânt la început și la sfârșitul expresiei.
    """
    text_n = _fara_diacritice(text_lower)
    for e in expresii:
        # "*" la finalul unui cuvânt = acceptă orice terminație (flexiuni RO)
        pat = re.escape(_fara_diacritice(e)).replace(r"\*", r"\w*")
        if re.search(rf"(?<!\w){pat}(?!\w)", text_n):
            return True
    return False


def clasifica(text: str) -> str:
    """
    Clasifică o cerere text în "unelte", "cod" sau "conversatie".

    Prioritate: "unelte" > "cod" > "conversatie" — dacă mesajul pare
    să aibă nevoie de o acțiune reală, asta câștigă indiferent de alte
    cuvinte prezente.
    """
    text_lower = (text or "").lower()

    if _contine_expresie(text_lower, CUVINTE_UNELTE) or _PATTERN_CAUTA.search(_fara_diacritice(text_lower)):
        return "unelte"

    if _contine_expresie(text_lower, CUVINTE_COD):
        return "cod"

    return "conversatie"


# Răspunsuri scurte care de obicei CONTINUĂ o conversație anterioară
# (confirmare/refuz/ambiguu), nu deschid un subiect nou. Dacă router-ul
# le-ar clasifica independent, "da" (fără cuvinte cheie) ar cădea mereu
# pe "conversatie" — chiar dacă răspunde la o întrebare de confirmare
# pusă de Gemini pe calea "unelte" (ex: git commit). Rezultatul ar fi
# ruperea fluxului de tool-calling la jumătate, cu risc de halucinație
# pe partea de fallback (NVIDIA/Groq nu au unelte reale).
_RASPUNSURI_SCURTE = (
    "da", "nu", "ok", "okay", "sigur", "confirm", "confirmă", "confirma",
    "anulează", "anuleaza", "renunță", "renunta", "continuă", "continua",
    "stop", "gata", "bine", "corect", "exact",
)


def este_raspuns_scurt_de_continuare(text: str) -> bool:
    """
    True dacă mesajul e scurt (≤4 cuvinte) și pare o continuare/confirmare
    a schimbului anterior, nu o cerere nouă și independentă.

    FIX: înainte se verifica `cuvant in text_curat` (substring), deci
    "ce dată e azi" (conține "da"), "minut" ("nu"), "book" ("ok") erau
    tratate drept confirmări și moșteneau categoria turei precedente.
    Acum se compară cuvinte întregi.
    """
    text_curat = (text or "").strip().lower().rstrip("!?.,")
    cuvinte = [c.strip("!?.,;:") for c in text_curat.split()]

    if not cuvinte or len(cuvinte) > 4:
        return False

    # FIX: înainte era any(...): "oprește serverul", "ok deschide vscode" sau
    # "da, deschide ecranul" erau tratate drept simple confirmări și moșteneau
    # categoria turei precedente (ex. "conversatie" -> NVIDIA, FĂRĂ unelte),
    # deși conțin o comandă reală. Acum TOATE cuvintele trebuie să fie
    # confirmări; orice alt cuvânt înseamnă cerere nouă, de clasificat normal.
    return all(c in _RASPUNSURI_SCURTE for c in cuvinte)