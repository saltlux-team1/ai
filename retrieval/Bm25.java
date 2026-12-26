// Plain BM25: Lucene StandardAnalyzer defaults, k1=1.2, b=0.75, chunk text only, question as written
// Usage: java -cp anserini-2.4.0-fatjar.jar retrieval/Bm25.java <chunks jsonl> <queries tsv> <output run file> [timings.json [depth]]
import com.fasterxml.jackson.databind.*;
import java.io.*;
import java.nio.file.*;
import java.text.Normalizer;
import java.util.LinkedHashMap;
import java.util.Map;
import org.apache.lucene.analysis.standard.StandardAnalyzer;
import org.apache.lucene.document.*;
import org.apache.lucene.index.*;
import org.apache.lucene.search.*;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.*;
import org.apache.lucene.util.*;

public class Bm25 {
  static String nfc(String s) { return Normalizer.normalize(s, Normalizer.Form.NFC); }
  record Hit(String chunkId, float score) {}

  public static void main(String[] x) throws Exception {
    int depth = x.length >= 5 ? Integer.parseInt(x[4]) : 1000;
    long indexStart = System.nanoTime();
    StandardAnalyzer an = new StandardAnalyzer();
    ObjectMapper json = new ObjectMapper();
    Directory dir = new ByteBuffersDirectory();
    try (IndexWriter w = new IndexWriter(dir, new IndexWriterConfig(an).setRAMBufferSizeMB(512));
         BufferedReader r = Files.newBufferedReader(Path.of(x[0]))) {
      String l;
      while ((l = r.readLine()) != null) {
        JsonNode o = json.readTree(l);
        Document d = new Document();
        d.add(new StringField("id", o.get("chunk_id").asText(), Field.Store.YES));
        d.add(new TextField("text", nfc(o.get("text").asText()), Field.Store.NO));
        w.addDocument(d);
      }
      w.forceMerge(1);
    }
    double indexSeconds = (System.nanoTime() - indexStart) / 1e9;
    Map<String, Double> queryMs = new LinkedHashMap<>();
    try (DirectoryReader r = DirectoryReader.open(dir);
         PrintWriter out = new PrintWriter(x[2], "UTF-8");
         BufferedReader q = Files.newBufferedReader(Path.of(x[1]))) {
      IndexSearcher s = new IndexSearcher(r);
      IndexSearcher.setMaxClauseCount(1 << 16);
      s.setSimilarity(new BM25Similarity(1.2f, 0.75f));
      QueryBuilder qb = new QueryBuilder(an); // a repeated query term is added once per occurrence
      System.out.println("Lucene " + Version.LATEST + ", chunks " + r.numDocs());
      String l;
      while ((l = q.readLine()) != null) {
        String[] c = l.split("\t", 2);
        long queryStart = System.nanoTime();
        TopDocs t = s.search(qb.createBooleanQuery("text", nfc(c[1]), BooleanClause.Occur.SHOULD), depth);
        StoredFields fields = s.storedFields();
        Hit[] hits = new Hit[t.scoreDocs.length];
        for (int i = 0; i < hits.length; i++) {
          ScoreDoc h = t.scoreDocs[i];
          hits[i] = new Hit(fields.document(h.doc).get("id"), h.score);
        }
        queryMs.put(c[0], (System.nanoTime() - queryStart) / 1e6);
        int rank = 1;
        for (Hit h : hits)
          out.println(c[0] + " Q0 " + h.chunkId() + " " + rank++ + " " + h.score() + " bm25");
      }
    }
    if (x.length >= 4) {
      json.writerWithDefaultPrettyPrinter().writeValue(Path.of(x[3]).toFile(),
          Map.of("index_seconds", indexSeconds, "depth", depth, "query_ms", queryMs));
    }
  }
}
