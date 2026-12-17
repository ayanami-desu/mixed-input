import Foundation

/// Pure stateless domain utilities shared across `MixedCore`:
/// - Explicit Shift / all-uppercase ASCII detection
/// - Exhaustive Xiaohe Shuangpin 2-key pair validity table (for distinguishing invalid-Shuangpin
///   2-letter English codes such as `db`/`ml`/`pr`/`qa`/`os` from valid syllables `ui`/`ts`/`go`).
enum InputTokenRules {
    /// Returns true iff `rawCode` is a non-empty all-ASCII span containing at least one uppercase letter
    /// (`A`–`Z`) and zero lowercase letters (`a`–`z`) — e.g. `J`, `JI`, `JG`, `JIUI`, `API`, `P1`, `FOO_BAR`.
    static func isExplicitAllUppercaseAscii(_ rawCode: String) -> Bool {
        var hasUpperLetter = false
        for ch in rawCode {
            guard ch.isASCII else { return false }
            if ch.isLowercase { return false }
            if ch.isUppercase { hasUpperLetter = true }
        }
        return hasUpperLetter
    }

    /// Returns true iff `rawCode` contains a contiguous run of at least 2 uppercase ASCII letters
    /// (e.g. `JG`, `JIUI`, `woysJG`, `ysSwiftUIxpjpmm`).
    static func hasExplicitMultiUpperRun(_ rawCode: String) -> Bool {
        var run = 0
        for ch in rawCode {
            if ch.isASCII && ch.isUppercase {
                run += 1
                if run >= 2 { return true }
            } else {
                run = 0
            }
        }
        return false
    }

    /// Returns true iff an ASCII alphabetic candidate token `token` was explicitly Shift-typed by the user
    /// in `rawCode` (`token == rawCode` with uppercase, or `>= 2` uppercase letters at non-uppercase boundaries).
    static func isExplicitShiftEnglishToken(_ token: String, in rawCode: String) -> Bool {
        guard !token.isEmpty, !rawCode.isEmpty else { return false }
        var upperCount = 0
        for ch in token where ch.isASCII && ch.isUppercase {
            upperCount += 1
        }
        guard upperCount > 0 else { return false }
        if token == rawCode {
            return true
        }
        guard upperCount >= 2 else { return false }
        var searchStart = rawCode.startIndex
        while searchStart < rawCode.endIndex,
              let range = rawCode.range(of: token, range: searchStart..<rawCode.endIndex) {
            let prevIsUpper: Bool = {
                guard range.lowerBound > rawCode.startIndex else { return false }
                let prev = rawCode[rawCode.index(before: range.lowerBound)]
                return prev.isASCII && prev.isUppercase
            }()
            let nextIsUpper: Bool = {
                guard range.upperBound < rawCode.endIndex else { return false }
                let next = rawCode[range.upperBound]
                return next.isASCII && next.isUppercase
            }()
            if !prevIsUpper && !nextIsUpper {
                return true
            }
            searchStart = rawCode.index(after: range.lowerBound)
        }
        return false
    }

    /// Exact set of valid 2-key lowercase Xiaohe Shuangpin codes (matching `config/shuangpin/xiaohe.json`).
    private static let xiaoheValidTwoKeyPairs: Set<String> = {
        let initials: [String: String] = [
            "b": "b", "p": "p", "m": "m", "f": "f", "d": "d", "t": "t", "n": "n", "l": "l",
            "g": "g", "k": "k", "h": "h", "j": "j", "q": "q", "x": "x", "r": "r", "z": "z",
            "c": "c", "s": "s", "y": "y", "w": "w", "v": "zh", "i": "ch", "u": "sh",
        ]
        let finals: [String: [String]] = [
            "a": ["a"], "o": ["uo", "o"], "e": ["e"], "i": ["i"], "u": ["u"], "v": ["v", "ui"],
            "q": ["iu"], "w": ["ei"], "r": ["uan"], "t": ["ue", "ve"], "y": ["un"], "p": ["ie"],
            "s": ["ong", "iong"], "d": ["ai"], "f": ["en"], "g": ["eng"], "h": ["ang"], "j": ["an"],
            "k": ["ing", "uai"], "l": ["iang", "uang"], "z": ["ou"], "x": ["ia", "ua"], "c": ["ao"],
            "b": ["in"], "n": ["iao"], "m": ["ian"],
        ]
        let zeroInitials: [String: String] = [
            "aa": "a", "oo": "o", "ee": "e", "ai": "ai", "ei": "ei", "ao": "ao",
            "ou": "ou", "an": "an", "en": "en", "er": "er", "ah": "ang", "eg": "eng",
        ]
        let validSyllables: Set<String> = [
            "a", "ai", "an", "ang", "ao",
            "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
            "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
            "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
            "e", "ei", "en", "eng", "er",
            "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
            "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
            "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
            "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
            "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
            "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
            "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
            "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve",
            "o", "ou",
            "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
            "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
            "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
            "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
            "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
            "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
            "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
            "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
            "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
        ]
        var pairs = Set<String>()
        pairs.reserveCapacity(420)
        for (code, syl) in zeroInitials where validSyllables.contains(syl) {
            pairs.insert(code)
        }
        for (ik, iv) in initials {
            for (fk, fvs) in finals {
                let code = ik + fk
                if pairs.contains(code) { continue }
                for fv in fvs where validSyllables.contains(iv + fv) {
                    pairs.insert(code)
                    break
                }
            }
        }
        return pairs
    }()

    static func isValidXiaoheTwoKeyPair(_ code: String) -> Bool {
        xiaoheValidTwoKeyPairs.contains(code.lowercased())
    }

    /// Returns true if `text` contains a 2-letter ASCII alphabetic token starting at an even Shuangpin
    /// keystroke offset whose 2-key span is NOT a valid Xiaohe Shuangpin syllable (`db`/`ml`/`pr`/`qa`/`os`).
    static func hasEvenAlignedInvalidShuangpinTwoKeyEnToken(
        _ text: String,
        isValidTwoKeyPair: (String) -> Bool = isValidXiaoheTwoKeyPair
    ) -> Bool {
        var keyOffset = 0
        var token = ""
        var tokenStartOffset = 0
        func flushToken() -> Bool {
            defer { token.removeAll(keepingCapacity: true) }
            guard token.count == 2, tokenStartOffset % 2 == 0 else { return false }
            return !isValidTwoKeyPair(token.lowercased())
        }
        for ch in text {
            if ch.isASCII && ch.isLetter {
                if token.isEmpty { tokenStartOffset = keyOffset }
                token.append(ch)
                keyOffset += 1
            } else {
                if !token.isEmpty && flushToken() { return true }
                if ch == " " {
                    continue
                } else if MixedTextFormatter.isCJK(ch) {
                    keyOffset += 2
                } else {
                    keyOffset += 1
                }
            }
        }
        if !token.isEmpty && flushToken() { return true }
        return false
    }
}
