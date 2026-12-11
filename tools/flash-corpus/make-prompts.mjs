// Deterministic prompt list for the Flash training corpus (HOTSTEP-1511).
//   node tools/flash-corpus/make-prompts.mjs [count=3000] [out=prompts.jsonl] [maxSeconds=150]
// Any prefix is a balanced sample (the order is shuffled). Captions never repeat the quant
// calibration or held-out set (engine/tools/flash-quant-prompts.json); seeds start at 5,000,000.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const count = +(process.argv[2] ?? 3000);
const outFile = process.argv[3] ?? 'prompts.jsonl';
const maxSeconds = +(process.argv[4] ?? 150);
let s = 0x5eed1511;
const rnd = () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const pick = (a) => a[Math.floor(rnd() * a.length)];
const weighted = (pairs) => { let r = rnd() * pairs.reduce((n, p) => n + p[1], 0); for (const [v, w] of pairs) if ((r -= w) < 0) return v; return pairs[0][0]; };

const genres = [
  'synth-pop with bright arpeggios and a four-on-the-floor kick', 'indie rock with jangly guitars and live drums', 'melodic death metal with tremolo riffs and blast beats',
  'smooth jazz trio with upright bass, brushed drums and piano', 'bebop quintet with fast saxophone and trumpet lines', 'bossa nova with nylon guitar and soft percussion',
  'trap with rolling hi-hats, 808 bass and dark pads', 'boom bap hip hop with dusty samples and a heavy snare', 'UK garage with skippy drums and chopped vocals',
  'deep house with warm sub bass and filtered chords', 'techno with a driving kick, acid lines and long builds', 'trance with supersaw leads and a rising breakdown',
  'dubstep with wobble bass and half-time drums', 'drum and bass with rolling breaks and a reese bass', 'ambient with evolving pads and soft textures',
  'lo-fi hip hop with a dusty Rhodes and mellow drums', 'neo-soul with warm keys, a tight pocket and layered harmonies', 'funk with slap bass, clavinet and horn stabs',
  'disco with strings, octave bass and a four-on-the-floor groove', 'country ballad with pedal steel and acoustic guitar', 'bluegrass with banjo, fiddle and upright bass',
  'folk with fingerpicked acoustic guitar and soft harmonies', 'Celtic folk with fiddle, whistle and bodhran', 'orchestral film score with strings, brass and timpani',
  'solo piano, intimate and slow', 'string quartet chamber piece', 'choral piece with sustained voices and organ', 'reggae with offbeat guitar and a deep one-drop',
  'dancehall with a bouncy riddim and bass', 'afrobeats with interlocking guitars, congas and a smooth groove', 'reggaeton with a dembow beat and plucked synths',
  'salsa with brass, congas and piano montuno', 'flamenco with fast guitar, handclaps and passionate singing', 'K-pop with polished synths, tight drums and a big chorus',
  'J-pop with bright guitars and a fast, catchy hook', 'city pop with slap bass, glossy keys and a breezy groove', 'Mandopop ballad with piano and strings',
  'Bollywood-style pop with tabla, strings and a lush arrangement', 'punk rock with fast power chords and shouted gang vocals', 'pop-punk with crunchy guitars and a big singalong chorus',
  'grunge with sludgy guitars and a raw voice', 'shoegaze with walls of reverb guitar and buried vocals', 'post-rock with swelling guitars and a slow build',
  'progressive rock with odd meters and long synth solos', 'hard rock with a big riff and a screaming guitar solo', 'blues with slide guitar and a shuffle groove',
  'gospel with Hammond organ, handclaps and a choir', 'R&B slow jam with a deep 808 and silky vocals', 'singer-songwriter ballad with acoustic guitar and light strings',
  'synthwave with gated drums and a retro arpeggio', 'darkwave with cold synths and a brooding low voice', 'industrial with distorted drums and harsh synths',
  'chiptune with square-wave leads and a fast tempo', 'video-game boss battle theme with orchestra and electric guitar', 'cinematic trailer with huge hits and risers',
  'swing big band with brass sections and a walking bass', 'tango with bandoneon, violin and a dramatic feel', 'polka with accordion and tuba',
  'Eurodance with a pumping beat, a rave piano and a catchy hook', 'psychedelic rock with phaser guitars and a hazy mix', 'math rock with tangled guitar rhythms',
  'emo with open chords and a cracking, earnest voice', 'acoustic cafe pop with ukulele and light percussion', 'minimal techno with sparse clicks and a deep sub',
  'Afro-house with percussion layers and a warm bass', 'baile funk with a heavy kick and a rough vocal', 'Turkish psychedelic folk with saz and a loose groove',
];
const moods = ['uplifting', 'melancholic', 'dreamy', 'aggressive', 'romantic', 'nostalgic', 'tense', 'playful', 'warm', 'dark', 'hopeful', 'laid-back', 'epic', 'intimate', 'energetic'];
const production = ['clean modern mix', 'warm analog tape sound', 'raw live recording', 'wide stereo and lots of reverb', 'tight dry mix', 'lo-fi character', 'polished radio mix', 'sparse arrangement'];
const vocals = { f: 'a female vocal', m: 'a male vocal', d: 'a male and female duet', c: 'a group choir', r: 'a rapper' };

// Short generic lines per language; verses and choruses are drawn from these.
const lines = {
  en: ['Walking through the city lights tonight', 'I can feel the morning coming on', 'Hold me close before the day is gone', 'Every road is leading back to you', 'We were young and we were running free', 'Rain is falling on the window pane', 'Nothing left to say but I stay', 'Carry me across the open sea', 'Sing it out and let the whole world hear', 'Dancing in the kitchen with the radio on', 'I keep your letter in my pocket still', 'Under the stars we make our own way', 'Turn the volume up and let it ring', 'All the little things I never said', 'Wake me when the summer comes again', 'Fire in my heart and thunder in my hands'],
  es: ['Caminando por la ciudad esta noche', 'Siento que ya viene la manana', 'Abrazame antes de que se acabe el dia', 'Todos los caminos me llevan a ti', 'Eramos jovenes y libres corriendo', 'La lluvia cae sobre mi ventana', 'No queda nada por decir pero me quedo', 'Llevame a traves del mar abierto', 'Canta fuerte que el mundo te escuche', 'Bailando en la cocina con la radio', 'Guardo tu carta en mi bolsillo', 'Bajo las estrellas hacemos nuestro camino', 'Sube el volumen y deja que suene', 'Todo lo que nunca te dije', 'Despiertame cuando vuelva el verano', 'Fuego en el corazon y trueno en las manos'],
  fr: ['Je marche dans les lumieres de la ville', 'Je sens le matin qui arrive', 'Serre-moi fort avant la fin du jour', 'Tous les chemins me ramenent a toi', 'Nous etions jeunes et libres', 'La pluie tombe sur la fenetre', 'Il ne reste rien a dire mais je reste', 'Emporte-moi sur la mer ouverte', 'Chante tout haut que le monde entende', 'On danse dans la cuisine avec la radio', 'Je garde ta lettre dans ma poche', 'Sous les etoiles on trace notre route', 'Monte le son et laisse sonner', 'Tout ce que je ne t ai jamais dit', 'Reveille-moi quand l ete reviendra', 'Du feu dans le coeur et du tonnerre dans les mains'],
  de: ['Ich gehe durch die Lichter der Stadt', 'Ich spure den Morgen schon kommen', 'Halt mich fest bevor der Tag vergeht', 'Jeder Weg fuhrt mich zu dir zuruck', 'Wir waren jung und frei und unterwegs', 'Der Regen fallt an mein Fenster', 'Es gibt nichts mehr zu sagen doch ich bleibe', 'Trag mich uber das offene Meer', 'Sing es laut damit die Welt es hort', 'Wir tanzen in der Kuche mit dem Radio', 'Deinen Brief trag ich noch immer bei mir', 'Unter den Sternen gehen wir unseren Weg', 'Dreh die Musik auf und lass sie klingen', 'All die Dinge die ich nie gesagt habe', 'Weck mich wenn der Sommer wiederkommt', 'Feuer im Herzen und Donner in den Handen'],
  pt: ['Caminhando pelas luzes da cidade', 'Sinto a manha chegando devagar', 'Me abraca antes que o dia acabe', 'Todos os caminhos levam a voce', 'Eramos jovens e livres correndo', 'A chuva cai na minha janela', 'Nao ha mais nada a dizer mas eu fico', 'Me leva pelo mar aberto', 'Canta alto que o mundo escute', 'Dancando na cozinha com o radio ligado', 'Guardo sua carta no meu bolso', 'Debaixo das estrelas fazemos o caminho', 'Aumenta o som e deixa tocar', 'Tudo que eu nunca te disse', 'Me acorda quando o verao voltar', 'Fogo no coracao e trovao nas maos'],
  it: ['Cammino tra le luci della citta', 'Sento il mattino che sta arrivando', 'Stringimi forte prima che finisca il giorno', 'Ogni strada mi riporta da te', 'Eravamo giovani e liberi', 'La pioggia cade sulla finestra', 'Non c e piu niente da dire ma resto', 'Portami attraverso il mare aperto', 'Canta forte che il mondo ascolti', 'Balliamo in cucina con la radio accesa', 'Tengo la tua lettera in tasca', 'Sotto le stelle facciamo la nostra strada', 'Alza il volume e lascia suonare', 'Tutto quello che non ti ho mai detto', 'Svegliami quando torna l estate', 'Fuoco nel cuore e tuono nelle mani'],
  ja: ['夜の街の光の中を歩いていく', '朝がもうすぐ来るのを感じている', '日が暮れる前に抱きしめて', 'どの道もあなたへ続いている', '僕らは若くて自由に走っていた', '窓に雨が降りつけている', '言葉はもういらないけどここにいる', '広い海を越えて連れて行って', '世界に届くまで大きな声で歌おう', 'ラジオを流して台所で踊る', 'あなたの手紙をまだ持っている', '星空の下で自分の道をゆく', '音を上げて響かせよう', '言えなかった小さなことばかり', '夏がまた来たら起こしてね', '胸に炎を手に雷を'],
  ko: ['도시의 불빛 속을 걸어가요', '아침이 오는 게 느껴져요', '하루가 끝나기 전에 안아줘요', '모든 길이 너에게로 이어져', '우리는 젊고 자유롭게 달렸어', '창문 위로 비가 내려요', '할 말은 없지만 난 여기 있어', '넓은 바다를 건너 나를 데려가', '세상이 들을 수 있게 크게 노래해', '라디오를 켜고 부엌에서 춤춰요', '네 편지를 아직 주머니에 넣고 있어', '별빛 아래 우리의 길을 가요', '볼륨을 높이고 울리게 해', '하지 못했던 작은 말들', '여름이 다시 오면 깨워줘', '가슴엔 불꽃 손에는 천둥'],
  zh: ['在城市的灯光里慢慢走着', '我感觉清晨正在到来', '天黑之前请紧紧抱住我', '每一条路都通向你', '那时我们年轻又自由', '雨点落在窗前', '没有什么可说但我留下', '带我越过辽阔的大海', '大声唱出来让全世界听见', '开着收音机在厨房里跳舞', '你的信我还放在口袋里', '在星空下走我们自己的路', '把音量调大让它响起来', '那些我从没说出口的小事', '夏天回来的时候叫醒我', '心里有火焰手里有雷声'],
};
const langs = [['en', 40], ['es', 8], ['fr', 6], ['de', 6], ['pt', 6], ['it', 5], ['ja', 9], ['ko', 7], ['zh', 6]];
const langName = { en: 'English', es: 'Spanish', fr: 'French', de: 'German', pt: 'Portuguese', it: 'Italian', ja: 'Japanese', ko: 'Korean', zh: 'Mandarin' };
const tags = { en: ['Verse', 'Chorus', 'Bridge'], es: ['Verso', 'Coro', 'Puente'], fr: ['Couplet', 'Refrain', 'Pont'], de: ['Strophe', 'Refrain', 'Bridge'], pt: ['Verso', 'Refrao', 'Ponte'], it: ['Strofa', 'Ritornello', 'Ponte'], ja: ['Verse', 'Chorus', 'Bridge'], ko: ['Verse', 'Chorus', 'Bridge'], zh: ['Verse', 'Chorus', 'Bridge'] };

const four = (pool) => { const p = [...pool].sort(() => rnd() - 0.5); return p.slice(0, 4).join('\n'); };
function lyricsFor(lang, seconds) {
  const [v, c, b] = tags[lang];
  const verses = seconds < 50 ? 1 : seconds < 100 ? 2 : 3;
  let out = '';
  const chorus = four(lines[lang]);
  for (let i = 0; i < verses; i++) {
    out += `[${v}]\n${four(lines[lang])}\n[${c}]\n${chorus}\n`;
    if (i === verses - 2 && verses > 2) out += `[${b}]\n${four(lines[lang])}\n`;
  }
  return out.trim();
}

const used = JSON.parse(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), '../../engine/tools/flash-quant-prompts.json'), 'utf8'));
const banned = new Set([...used.calib, ...used.heldout].map((p) => p.caption));
const secsPool = [[30, 2], [45, 3], [60, 4], [75, 3], [90, 3], [120, 3], [150, 2]].filter(([n]) => n <= maxSeconds);
const rows = [];
for (let i = 0; rows.length < count; i++) {
  const instrumental = rnd() < 0.25;
  const lang = instrumental ? 'none' : weighted(langs);
  const vocal = instrumental ? 'instrumental' : weighted([['f', 4], ['m', 4], ['d', 1], ['c', 1], ['r', 0.5]]);
  const g = pick(genres);
  const seconds = weighted(secsPool);
  const rapOk = /hip hop|trap|garage|drill|baile|dancehall/.test(g);
  const v = vocal === 'r' && !rapOk ? 'm' : vocal;
  const parts = [g, instrumental ? 'instrumental, no vocals' : `${vocals[v]}${lang !== 'en' ? ` singing in ${langName[lang]}` : ''}`, `${pick(moods)} mood`, pick(production)];
  const caption = parts[0][0].toUpperCase() + parts[0].slice(1) + ', ' + parts.slice(1).join(', ') + '.';
  if (banned.has(caption)) continue;
  rows.push({
    id: '', group: instrumental ? 'instrumental' : 'vocal', lang, caption,
    lyrics: instrumental ? (rnd() < 0.5 ? '' : '[Instrumental]') : lyricsFor(lang, seconds),
    seconds, seed: 5000000 + i, depth: 2,
  });
}
rows.forEach((r, i) => (r.id = 'fc' + String(i).padStart(5, '0')));
fs.writeFileSync(outFile, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
const by = (k) => rows.reduce((m, r) => ((m[r[k]] = (m[r[k]] || 0) + 1), m), {});
console.log(`${rows.length} prompts -> ${outFile}`, by('group'), by('lang'), `mean ${(rows.reduce((n, r) => n + r.seconds, 0) / rows.length).toFixed(0)} s`);
